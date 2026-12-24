#!/usr/bin/env python3
"""Chat with the packed INT4 target, image encoder and DFlash-2 assistant."""
import argparse
import itertools
import json
import os
import queue
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from glimmer_protocol import BadOutput, Channels, Policy, fail, history

MODEL = os.environ.get("GLIMMER_MODEL_NAME") or "muse-glimmer"
EFFORTS = ("low", "medium", "high", "xhigh")
EFFORT_ALIASES = {"none": "low", "minimal": "low", "max": "xhigh"}
SAMPLING = ("temperature", "top_k", "top_p", "min_p")
# Accepted only at their neutral values; anything else is refused, never ignored.
NEUTRAL = dict(presence_penalty=0, frequency_penalty=0, repetition_penalty=1)
MAX_OUTPUT = 16384  # runner/request.cpp rejects a larger budget


def default_sampling():
    raw = os.environ.get("GLIMMER_DEFAULT_SAMPLING")
    if not raw:
        return {}
    value = json.loads(raw)
    if (not isinstance(value, dict) or set(value) - set(SAMPLING) or
            any(type(v) not in (int, float) for v in value.values()) or
            type(value.get("top_k", 0)) is not int):
        raise SystemExit("GLIMMER_DEFAULT_SAMPLING must be a JSON object with numeric "
                         "temperature, top_p, min_p and integer top_k")
    return value


class ChatFormat:
    def __init__(self, root):
        target = root / "packed-int4"
        self.tok = Tokenizer.from_file(str(target / "tokenizer.json"))
        self.bos = json.loads((target / "tokenizer_config.json").read_text(encoding="utf-8"))["bos_token"]
        source = (target / "chat_template.jinja").read_text(encoding="utf-8")
        # Generation spans mark training labels only. Retain their whitespace rules.
        source = re.sub(r"{%- (?:end)?generation %}", "{%- set span = true %}", source)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = fail
        self.template = env.from_string(source)

    def encode(self, messages, effort, date=None, policy=None, images=None):
        if isinstance(effort, str):
            effort = EFFORT_ALIASES.get(effort, effort)
        if effort not in EFFORTS:
            fail("unsupported reasoning_effort")
        policy = policy or Policy({})
        messages = history(messages, images)
        # The native template has no tool_choice or thinking switch.
        # Restrict available schemas and prime the corresponding recipient.
        if policy.required:
            messages.append(dict(role="developer", content=(
                "You must call the appropriate provided function(s) now. "
                "Use a separate message for each call. Do not answer directly.")))
        if policy.tools and not policy.parallel:
            messages.append(dict(role="developer", content="Use at most one function call in this turn."))
        text = self.template.render(
            messages=messages, tools=policy.tools,
            reasoning_effort=effort, add_generation_prompt=True, bos_token=self.bos,
            current_date=date or datetime.now(timezone.utc).date().isoformat())
        return self.tok.encode(text + policy.prefix, add_special_tokens=False).ids

    def decode(self, ids, policy=None):
        channels = Channels(policy or Policy({}), lambda delta: None)
        channels.feed(self.tok.decode(ids, skip_special_tokens=False))
        return channels.finish()[0]


class Runner:
    def __init__(self, args):
        self.args = args
        self.format = ChatFormat(args.model_dir)
        self.defaults = default_sampling()
        # Generations at a time; /health and /v1/models do not take one.
        self.slots = threading.Semaphore(args.slots)
        self.vision_lock = threading.Lock()
        self.send_lock = threading.Lock()
        self.numbers = itertools.count(1)
        self.calls = {}  # request id -> queue of the runner's rows, None once it is gone
        self.gone = False
        self.log = open(args.log, "a", encoding="utf-8", buffering=1) if args.log else None
        self.vision = None
        cmd = [str(args.runner.resolve()), str(args.model_dir), "--serve-stdio",
               "--gpus", str(args.gpus), "--capacity", str(args.capacity), "--slots", str(args.slots)]
        for flag in ("cvec", "cvec_scale", "cvec_layers"):
            value = getattr(args, flag)
            if value is not None:
                cmd.extend(["--" + flag.replace("_", "-"), str(value)])
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, text=True, bufsize=1)
        try:
            if not json.loads(self.proc.stdout.readline() or "{}").get("ready"):
                raise RuntimeError("runner failed to initialize")
        except BaseException:
            self.close()
            raise
        self.reader = threading.Thread(target=self.deliver, daemon=True)
        self.reader.start()

    def deliver(self):
        """Hand every row to the request it belongs to."""
        try:
            for line in self.proc.stdout:
                row = json.loads(line)
                call = self.calls.get(row.get("id"))
                if call:
                    call.put(row)
        finally:
            self.gone = True
            for call in list(self.calls.values()):
                call.put(None)

    def send(self, line):
        with self.send_lock:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write("QUIT\n")
        except BrokenPipeError:
            pass
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        if hasattr(self, "reader"):
            self.reader.join(timeout=10)
        self.proc.stdout.close()
        if self.log:
            self.log.close()

    def note(self, text):
        if self.log:
            self.log.write(f"{datetime.now().isoformat(timespec='seconds')} {text}\n")

    def generate(self, params, payload, channels, decoder, chunk, alive, prompt, sampled):
        number = next(self.numbers)
        rows = self.calls[number] = queue.Queue()
        stopped = False

        def stop():
            nonlocal stopped
            stopped = True
            self.send(f"stop {number}")

        def read():
            while True:
                try:
                    row = rows.get(timeout=0.5)
                except queue.Empty:
                    # A long prompt has no rows to answer; a client can leave meanwhile.
                    if not stopped and not alive():
                        stop()
                    continue
                if row is None:
                    raise RuntimeError("runner exited")
                return row

        try:
            if self.gone:
                raise RuntimeError("runner exited")
            # The id comes first, so that the runner can name the request in any error.
            line = json.dumps(dict(id=number, **params), allow_nan=False)
            if payload is None:
                self.send(line)
                row = read()
            else:
                # Nothing may come between the request and its image rows.
                with self.send_lock:
                    self.proc.stdin.write(line + "\n")
                    self.proc.stdin.flush()
                    row = rows.get()
                    if row and "error" not in row:
                        if row.get("image_bytes") != len(payload):
                            self.proc.kill()
                            raise RuntimeError("incompatible image protocol")
                        self.proc.stdin.buffer.write(payload)
                        self.proc.stdin.buffer.flush()
                if row is None:
                    raise RuntimeError("runner exited")
                if "error" not in row:
                    row = read()
            if "error" in row:
                fail(row["error"])
            # Always drain the current response on disconnect or malformed output:
            # its slot is free only after the last row.
            message, finish = None, "cancelled"
            try:
                chunk({"role": "assistant"})
                while "delta" in row:
                    text = "".join(decoder.step(self.format.tok, i) or "" for i in row["delta"])
                    channels.feed(text)
                    if stopped or (not channels.stopped and not alive()):
                        break
                    self.send(f"{'stop' if channels.stopped else 'next'} {number}")
                    row = read()
                if "delta" not in row and not stopped:
                    message, finish = channels.finish()
            except ValueError:
                finish = "error"
                raise
            finally:
                while "delta" in row and self.proc.poll() is None:
                    self.send(f"stop {number}")
                    row = read()
                self.note(f"request prompt={prompt} cached={row.get('cached_tokens')} "
                          f"restored={row.get('restored_tokens')} parked={row.get('parked')} "
                          f"completion={len(row.get('ids', ()))} tok_s={row.get('tok_s', 0):.1f} "
                          f"joint={row.get('joint_rounds')}/{row.get('rounds')} "
                          f"mode={'sampled' if sampled else 'greedy'} finish={finish} "
                          f"wall_s={row.get('wall_s', 0):.2f}")
            return row, message, finish
        finally:
            del self.calls[number]

    def complete(self, request, send=None, alive=lambda: True, *, body_size=0):
        if not isinstance(request, dict):
            fail("expected a JSON object")
        model = request.get("model")
        if model is not None and not isinstance(model, str):
            fail("model must be a string")
        if request.get("n", 1) != 1:
            fail("n must be 1")
        fmt = request.get("response_format")
        if fmt is not None and (not isinstance(fmt, dict) or fmt.get("type") != "text"):
            fail("response_format must be {\"type\": \"text\"}: this server has no JSON or schema mode")
        for key, neutral in NEUTRAL.items():
            if request.get(key) is not None and request[key] != neutral:
                fail(f"{key} is not supported (only {neutral})")
        if request.get("logit_bias"):
            fail("logit_bias is not supported")
        if request.get("logprobs") or request.get("top_logprobs"):
            fail("logprobs are not supported")
        stream = request.get("stream", False)
        opts = request.get("stream_options")
        if opts is None:
            opts = {}
        if type(stream) is not bool or not isinstance(opts, dict):
            fail("invalid stream options")
        if type(opts.get("include_usage", False)) is not bool:
            fail("include_usage must be boolean")
        if stream and send is None:
            fail("stream requires an event sink")
        limit = request.get("max_completion_tokens", request.get("max_tokens", self.args.max_tokens))
        if type(limit) is not int or limit < 1:
            fail("max_tokens must be a positive integer")
        policy = Policy(request)
        effort = request.get("reasoning_effort")
        if effort is None:
            effort = request.get("chat_template_kwargs", {}).get("reasoning_effort")
        if effort is None:
            effort = self.args.reasoning_effort
        urls = []
        ids = self.format.encode(request.get("messages"), effort, policy=policy, images=urls)
        # The runner's own line limit: 16 bytes per context slot.
        if not urls and body_size > max(1 << 20, self.args.capacity * 16):
            fail("text request too large for this context")
        if urls:
            with self.vision_lock:
                if self.vision is None:
                    from glimmer_vision import Vision
                    self.vision = Vision(self.args.model_dir, self.args.vision_device)
                ids, images = self.vision.prepare(ids, urls, self.format.tok)
        # A client's budget is an upper bound: serve what the runner and the context can hold.
        limit = min(limit, MAX_OUTPUT, self.args.capacity - len(ids) - 16)
        if limit < 1:
            fail("prompt exceeds capacity minus 16 reserved tokens")
        params = {k: request[k] for k in (*SAMPLING, "seed") if request.get(k) is not None}
        for key, value in self.defaults.items():
            params.setdefault(key, value)
        if "seed" in params and (type(params["seed"]) is not int or
                                 not -(2**63) <= params["seed"] < 2**64):
            fail("seed must be a 64-bit integer")
        temperature = params.get("temperature", 0)
        sampled = type(temperature) in (int, float) and temperature > 0
        # The runner waits for next/stop after every round, so stop strings
        # and a vanished client end the generation within one round.
        params.update(ids=ids, max_tokens=limit, stream=True, feedback=True,
                      reuse=request.get("prefix_cache", True))
        meta = dict(id="chatcmpl-" + uuid.uuid4().hex, created=int(time.time()), model=model or MODEL)

        def chunk(delta, finish=None):
            if stream:
                send(dict(**meta, object="chat.completion.chunk",
                          choices=[dict(index=0, delta=delta, finish_reason=finish)]))

        channels = Channels(policy, chunk)
        decoder = DecodeStream(skip_special_tokens=False)
        payload = None
        with self.slots:
            if urls:
                params["image_rows"] = sum(h * w for _, _, (h, w) in images)
                with self.vision_lock:
                    payload, vision_stats = self.vision.features(images)
                if len(payload) != params["image_rows"] * 6656 * 2:
                    raise RuntimeError("unexpected image embedding size")
            if not alive():
                raise ConnectionAbortedError("client left before generation")
            row, message, finish = self.generate(params, payload, channels, decoder, chunk, alive, len(ids), sampled)
        if finish == "cancelled":
            raise ConnectionAbortedError("client disconnected; generation cancelled")
        output = row.pop("ids")
        usage = dict(prompt_tokens=len(ids), completion_tokens=len(output),
                     total_tokens=len(ids) + len(output),
                     prompt_tokens_details=dict(cached_tokens=row["cached_tokens"]))
        row["prefill_ms"] = row["pp_s"] * 1000
        if urls:
            row.update(vision_stats)
        if stream:
            chunk({}, finish)
            if opts.get("include_usage"):
                send(dict(**meta, object="chat.completion.chunk", choices=[], usage=usage, timings=row))
            return
        return dict(**meta, object="chat.completion",
                    choices=[dict(index=0, message=message, finish_reason=finish)],
                    usage=usage, timings=row)


class Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except ConnectionError:
            # A client can leave while queued behind other completions.
            self.close_connection = True

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def reply(self, status, body):
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message):
        self.reply(status, {"error": {"message": message, "code": status}})

    def alive(self):
        # A closed client socket reads as EOF; pipelined bytes mean it is still there.
        try:
            ready, _, _ = select.select([self.connection], [], [], 0)
            return not ready or self.connection.recv(1, socket.MSG_PEEK) != b""
        except (OSError, ValueError):
            return False

    def do_GET(self):
        if self.path == "/health":
            ok = self.server.runner.proc.poll() is None
            self.reply(200 if ok else 503, {"status": "ok" if ok else "offline"})
        elif self.path == "/v1/models":
            self.reply(200, dict(object="list", data=[
                dict(id=MODEL, object="model", created=0, owned_by="local")]))
        else:
            self.error(404, "unknown endpoint")

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.error(404, "unknown endpoint")
        started = False

        def event(value):
            nonlocal started
            if not started:
                started = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            data = json.dumps(value) if value is not None else "[DONE]"
            self.wfile.write(("data: " + data + "\n\n").encode())
            self.wfile.flush()

        try:
            size = int(self.headers.get("Content-Length", 0))
            if size <= 0:
                fail("expected 1 to 1048576 bytes")
            if size > 128 << 20:
                fail("expected a request up to 128 MiB")
            request = json.loads(self.rfile.read(size))
            result = self.server.runner.complete(request, event, self.alive, body_size=size)
            if started:
                return event(None)
        except (ValueError, RecursionError) as exc:
            # 502 marks a malformed generation: clients retry it, and an unseeded retry samples a new reply.
            code = 502 if isinstance(exc, BadOutput) else 400
            self.server.runner.note(f"rejected {code} {exc} {getattr(exc, 'detail', '')}".rstrip())
            if started:
                event(dict(error=dict(message=str(exc), code=code)))
                return event(None)
            return self.error(code, str(exc))
        except (RuntimeError, OSError) as exc:
            if started:
                return
            return self.error(503, str(exc))
        self.reply(200, result)


def chat(runner, prompt):
    history = []
    while True:
        try:
            text = prompt if prompt is not None else input("> ")
        except EOFError:
            return
        history.append({"role": "user", "content": text})
        try:
            response = runner.complete({"messages": history})
        except ValueError as exc:
            history.pop()
            if prompt is not None:
                raise
            print(exc, file=sys.stderr)
            continue
        choice = response["choices"][0]
        answer = choice["message"]["content"]
        print(answer, flush=True)
        stats = response["timings"]
        print(f"{response['usage']['completion_tokens']} tokens, {stats['tok_s']:.2f} tok/s decode, "
              f"{stats['wall_s']:.3f} s total, {choice['finish_reason']}", file=sys.stderr)
        if prompt is not None:
            return
        history.append(dict(role="assistant", content=answer))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("chat", "serve"))
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--runner", type=Path, default=Path("build/glimmer_runner.exe" if os.name == "nt" else "build/glimmer_runner"))
    parser.add_argument("--gpus", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--vision-device", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--vision-preload", action="store_true",
                        help="load the image encoder at startup and keep its working memory")
    parser.add_argument("--capacity", "--max-context", type=int, default=12288)
    parser.add_argument("--slots", type=int, choices=(1, 2), default=1,
                        help="conversations that generate at the same time, each with the full capacity")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", choices=EFFORTS, default="low")
    parser.add_argument("--cvec", type=Path)
    parser.add_argument("--cvec-scale", type=float)
    parser.add_argument("--cvec-layers")
    parser.add_argument("--prompt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument("--log", type=Path, default=os.environ.get("GLIMMER_LOG"),
                        help="append runner stderr and one line per request (env GLIMMER_LOG)")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    runner = Runner(args)
    try:
        if args.vision_preload:
            from glimmer_vision import Vision
            runner.vision = Vision(args.model_dir, args.vision_device)
            print(f"Vision preloaded: {runner.vision.warm()}", file=sys.stderr, flush=True)
        if args.command == "chat":
            chat(runner, args.prompt)
        else:
            with ThreadingHTTPServer((args.host, args.port), Handler) as server:
                server.runner = runner
                print(f"Serving on {server.server_address}", file=sys.stderr, flush=True)
                server.serve_forever()
    finally:
        runner.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass

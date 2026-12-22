"""Opt-in CUDA model gate for packed Nano sampling (no server, two sequential loads)."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
from queue import Queue
import subprocess
from threading import Thread
from urllib.parse import quote


def read_ids(path):
    return [int(t) for t in path.read_text().replace(',', ' ').split()]


@contextmanager
def engine(args, variant):
    env = os.environ.copy()
    env.update(NCX_GPU_TOP512=str(int(variant in ('top', 'both'))),
               NCX_SPEC_SAMPLED=str(int(variant in ('spec', 'both'))))
    if args.variant in ('spec', 'both'):
        # Force actual verify windows for coverage, not as a performance recommendation.
        env.update(NCX_CPU_EXPERTS='0', NCX_SPEC_MTPGATE='0', NCX_SPEC_MTPMARGIN='-1', NCX_SPEC_MAXT='6')
    cmd = [args.exe, 'serve', '--model', args.model, '--dmtp5', args.dmtp5,
           '--ctx', str(args.ctx), '--spec', '1']
    if args.vision:
        cmd.extend(['--vision', args.vision, '--vision-mode', 'cpu'])
    with subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding='utf-8', bufsize=1) as proc:
        lines = Queue()

        def reader():
            for line in proc.stdout:
                lines.put(line.split())
            lines.put(None)

        thread = Thread(target=reader, daemon=True)
        thread.start()

        def get():
            line = lines.get(timeout=args.timeout)
            if line is None:
                raise RuntimeError(f'{variant}: ncx closed its output (exit={proc.poll()})')
            return line

        def send(line):
            proc.stdin.write(line + '\n')
            proc.stdin.flush()

        def gen(ids, count, *, stop_after=None, image=None):
            command = f'GEN {count} temperature=0.9 top_k=256 top_p=0.94 min_p=0.005 seed=4104'
            if image:
                command += ' image=' + quote(str(image.resolve()), safe='')
            send(command + ' ' + ','.join(map(str, ids)))
            output, reused = [], 0
            while True:
                fields = get()
                if not fields:
                    continue
                if fields[0] == 'T':
                    output.append(int(fields[1]))
                    if stop_after == len(output):
                        send('STOP')
                elif fields[0] == 'RESUME':
                    reused = int(fields[1])
                elif fields[0] == 'DONE':
                    made, prompt_count, finish = int(fields[1]), int(fields[2]), fields[5]
                    if (made, prompt_count, int(fields[8])) != (len(output), len(ids), reused):
                        raise RuntimeError(f'{variant}: inconsistent DONE: {fields}')
                    return output, finish, reused, int(fields[7])
                elif fields[0] == 'ERR':
                    raise RuntimeError(' '.join(fields))

        try:
            while True:
                line = get()
                if line and line[0] == 'READY':
                    break
            yield gen
            send('QUIT')
            if proc.wait(timeout=args.timeout):
                raise RuntimeError(f'{variant}: ncx failed on quit')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            thread.join()


def exercise(args, variant, prompt):
    with engine(args, variant) as gen:
        ref, finish, _, drafted = gen(prompt, 64)
        if len(ref) < 32 or (variant in ('spec', 'both') and not drafted):
            raise RuntimeError(f'{variant}: use a prompt with longer generation and actual DMTP drafts')
        other = next(t for t in prompt if t != ref[-1])
        continuation = gen(prompt + ref[:-1] + [other], 24)
        if continuation[2] <= len(prompt):
            raise RuntimeError(f'{variant}: did not restore a generated-token checkpoint')
        short = gen(prompt, 1)
        if short[0] != ref[:1] or short[3]:
            raise RuntimeError(f'{variant}: incorrect one-token generation')
        cancelled = gen(prompt, 128, stop_after=20)
        if cancelled[1] != 'stopped' or cancelled[0][:len(ref)] != ref[:len(cancelled[0])]:
            raise RuntimeError(f'{variant}: cancellation did not emit just a serial prefix')
        resumed = gen(prompt + ref[:5] + [other], 24)
        if resumed[2] < len(prompt):
            raise RuntimeError(f'{variant}: prompt checkpoint lost after cancellation')
        boundary = gen((prompt * (args.ctx // len(prompt) + 1))[:args.ctx - 2], 8)
        if len(boundary[0]) > 2 or boundary[3]:
            raise RuntimeError(f'{variant}: verified past context limit')
        results = [(ref, finish), short[:2], continuation[:2], resumed[:2], boundary[:2]]
        if args.image:
            images = gen(read_ids(args.image_ids_file), 24, image=args.image)
            if images[2] or images[3]:
                raise RuntimeError(f'{variant}: image prompt reused a text checkpoint or DMTP')
            results.extend([images[:2], gen(prompt, 24)[:2]])
        return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for required in ('exe', 'model', 'dmtp5'):
        p.add_argument('--' + required, required=True)
    p.add_argument('--ids-file', type=Path, required=True, help='CSV/space-separated text prompt, 16+ tokens')
    p.add_argument('--variant', choices=('top', 'spec', 'both'), required=True)
    p.add_argument('--ctx', type=int, default=512)
    p.add_argument('--timeout', type=int, default=180, help='seconds until the next engine output line')
    p.add_argument('--vision')
    p.add_argument('--image', type=Path)
    p.add_argument('--image-ids-file', type=Path, help='tokenized prompt including all image placeholders')
    args = p.parse_args()
    prompt = read_ids(args.ids_file)
    if not 16 <= len(prompt) < args.ctx - 64 or len(set(prompt)) < 2:
        p.error('use a varied prompt of at least 16 tokens with 64+ context positions remaining')
    if len([x for x in (args.vision, args.image, args.image_ids_file) if x is not None]) not in (0, 3):
        p.error('--vision, --image and --image-ids-file must be provided together')
    control = exercise(args, 'control', prompt)
    candidate = exercise(args, args.variant, prompt)
    for name, a, b in zip(('normal', 'one-token', 'generated checkpoint', 'cancel/reuse', 'context bound', 'image', 'after image'), control, candidate):
        if a != b:
            raise RuntimeError(f'{args.variant}: sampled token/finish mismatch for {name}')
    print(f'ncx sampling protocol {args.variant}: PASS')


if __name__ == '__main__':
    main()

from pathlib import Path
R = Path(__file__).resolve().parent
s = (R / 'prepare_desalign_cpu.py').read_text()
assert "dst = WORK / 'ports' / 'desalign_cpu'" in s
s = s.replace("dst = WORK / 'ports' / 'desalign_cpu'", "dst = WORK / 'ports' / 'desalign_gpu'").replace("new = text.replace('.cuda()', '.cpu()')", 'new = text').replace('CUDA tensor placement changed to CPU', 'Original CUDA placements retained')
exec(compile(s, str(R / 'prepare_desalign_gpu.py'), 'exec'))

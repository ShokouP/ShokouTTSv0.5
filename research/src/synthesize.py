"""Batch CLI for the frozen acoustic model and the matched post-training adapters."""
import argparse
import os
from pathlib import Path
import re


def parse_args(argv=None):
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(
        description="ShokouTTS 0.6a 粤语单音节实验。输入小写粤拼加 1–6 调号，用空格分隔。",
        epilog="例如 python src/synthesize.py --method direct gaa1 sam1 sap1 --output demo.wav\n"
               "仅处理单音节序列，无汉字转写、句子韵律或古音推断。通过声韵表不保证组合在词典或训练集中出现。",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("items", nargs="+", metavar="JYUTPING", help="每项恰好一个拼式，末位为 1 到 6")
    p.add_argument("--method", choices=("world", "sft", "best", "group", "direct"), default="world",
                   help="初训或四种控制器，均使用 WORLD 声码器，默认 world")
    p.add_argument("--model", type=Path, default=root / "results/acoustic/acoustic.safetensors",
                   help="声学基座 safetensors 文件")
    p.add_argument("--post", type=Path, default=root / "results/post",
                   help="控制器目录，内含 controls.safetensors 和方法权重。默认种子 2795，world 不读取")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="默认 cpu")
    p.add_argument("--rate", type=float, default=1., help="语速倍率 0.7 至 1.5")
    p.add_argument("--output", type=Path, default=Path("demo.wav"), help="24 kHz 单声道 PCM16 WAV")
    opt = p.parse_args(argv)
    if not .7 <= opt.rate <= 1.5:
        p.error("语速需在 0.7 至 1.5 之间")
    if opt.output.suffix.lower() != ".wav":
        p.error("输出文件名必须以 .wav 结尾")
    for item in opt.items:
        if not re.fullmatch("[a-z]+[1-6]", item):
            p.error(f"{item!r} 非单音节小写粤拼，请在末尾加 1–6 调号")
    return p, opt


def main(argv=None):
    parser, opt = parse_args(argv)
    if opt.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    from acoustic import load_model, read_jyutping, labels
    from adapter import attach
    from speak import save_sequence, synth, world
    torch.set_num_threads(2)
    for item in opt.items:
        try:
            labels(read_jyutping(item))
        except (KeyError, ValueError):
            parser.error(f"模型声韵表不支持 {item!r}")
    files = [opt.model]
    if opt.method != "world":
        files += [opt.post / (stem + ".safetensors") for stem in ("controls", opt.method)]
    for f in files:
        if not f.is_file():
            parser.error(f"缺少权重文件 {f}")
    model = load_model(opt.model, opt.device)
    if opt.method != "world":
        model = attach(model, opt.post, opt.method, opt.device)
    clips = []
    for pos in range(0, len(opt.items), 64):
        features = synth(model, opt.items[pos:pos+64], opt.device, opt.rate)
        clips.extend(world(z) for z in features)
    opt.output.parent.mkdir(parents=True, exist_ok=True)
    save_sequence(opt.output, clips)
    print(f"{opt.method} | {len(clips)} syllables | 24000 Hz mono PCM16 | {opt.output}")


if __name__ == "__main__":
    main()

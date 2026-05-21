import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from argparse import ArgumentParser
import os
from tqdm import tqdm
import logging
import jsonlines
from funasr import AutoModel
import soundfile as sf


def set_whisper(model_dir):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_dir, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)

    processor = AutoProcessor.from_pretrained(model_dir)

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
    )
    return pipe


def main():
    parser = ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument(
        "--model_dir", type=str, required=True, help="dir of whisper-large-v3"
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--language", type=str, required=True)
    parser.add_argument(
        "--number", type=int, required=True, help="number of samples in the dataset"
    )
    parser.add_argument("--multi", action="store_true")
    parser.add_argument("--dataset", type=str, required=False)
    args = parser.parse_args()

    # Set log
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if args.language not in ["zh", "en"]:
        raise NotImplementedError("lang support only 'zh' and 'en' for now.")
    if args.language == "en":
        pipe = set_whisper(args.model_dir)
    elif args.language == "zh":
        model = AutoModel(
            model="paraformer-zh",
            model_revision="v2.0.4",
            vad_model="fsmn-vad",
            vad_model_revision="v2.0.4",
            punc_model="ct-punc-c",
            punc_model_revision="v2.0.4",
            hub="ms",
        )

    # ASR
    logging.info("<========ASR starts========>")
    if args.multi:
        with (
            open(args.dataset, "r") as data,
            jsonlines.open(
                os.path.join(args.output_dir, "asr_text.jsonl"), mode="w"
            ) as f,
        ):
            for item in tqdm(jsonlines.Reader(data), total=args.number):
                for i in range(item["num_round"]):
                    audio_file = os.path.join(
                        os.path.join(args.input_dir, str(item["id"])),
                        "chat_" + str(i) + ".wav",
                    )
                    if os.path.exists(audio_file):
                        if args.language == "en":
                            result = pipe([audio_file], batch_size=1)
                        elif args.language == "zh":
                            result = model.generate(input=audio_file)
                        item["dialogue"][i]["output_text"] = result[0]["text"].strip()
                    else:
                        item["dialogue"][i]["output_text"] = " "
                f.write(item)
    else:
        with jsonlines.open(
            os.path.join(args.output_dir, "asr_text.jsonl"), mode="w"
        ) as f:
            for i in tqdm(range(args.number)):
                audio_file = os.path.join(args.input_dir, (str(i).zfill(4) + ".wav"))
                if os.path.exists(audio_file):
                    if args.language == "en":
                        waveform, sample_rate = sf.read(audio_file)
                        if len(waveform) / sample_rate > 30:
                            result = [{"text": ""}]
                        else:
                            result = pipe([audio_file], batch_size=1)
                    elif args.language == "zh":
                        result = model.generate(input=audio_file)
                    f.write({str(i).zfill(4): result[0]["text"].strip()})
                else:
                    result = " "
                    f.write({str(i).zfill(4): result})


if __name__ == "__main__":
    main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from emphasis_classifier.utils import infer_utils as emphclass_utils
from transformers import Wav2Vec2ForAudioFrameClassification
from evaluation_pipeline.utils import eval_utils as empheval
from simalign import SentenceAligner
import whisperx

import os
import argparse
import sys
import shutil
import warnings

import pandas as pd
from tqdm import tqdm

tqdm.pandas()

import logging

logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)


SKIP_REASON_MISSING_AUDIO = "missing_audio"


def _ensure_tracking_columns(df):
    df = df.copy()
    if "missing_audio" not in df.columns:
        df["missing_audio"] = False
    if "skip_reason" not in df.columns:
        df["skip_reason"] = None
    return df


def _init_object_column(df, column_name, default_factory):
    df[column_name] = pd.Series(
        [default_factory() for _ in range(len(df))],
        index=df.index,
        dtype="object",
    )
    return df


def annotate_missing_audio(df, verbose=True):
    df = _ensure_tracking_columns(df)
    missing_mask = ~df["tgt_audiopath"].apply(os.path.exists)
    df["missing_audio"] = missing_mask
    df.loc[missing_mask, "skip_reason"] = SKIP_REASON_MISSING_AUDIO

    missing_count = int(missing_mask.sum())
    if verbose:
        print(f"Rows with missing audio to skip: {missing_count}")
        if missing_count > 0:
            print("Missing audio files (showing up to 10):")
            print(
                df.loc[missing_mask, ["id", "tgt_audiopath"]]
                .head(10)
                .to_string(index=False)
            )
            print(
                "These rows will be skipped during decoding and assigned zero metrics."
            )

    return df, missing_mask


def batch_transcribe_whisperx(df, compute_type="float32", modelname="large-v2"):
    print("1. Getting transcription and time-alignment")

    df, missing_mask = annotate_missing_audio(df, verbose=True)
    df = _init_object_column(df, "transcription", lambda: "")
    df = _init_object_column(df, "word_boundaries", list)

    valid_df = df.loc[~missing_mask].copy()
    if len(valid_df) == 0:
        print("No valid audio rows left for WhisperX transcription.")
        return df

    unique_languages = valid_df["tgt_lang"].unique()
    if len(unique_languages) > 1:
        raise ValueError(
            "Multiple languages detected in the DataFrame. This is not supported. "
            "Please split the DataFrame by language and run the evaluation script on each language separately."
        )
    lang = unique_languages[0]

    device = "cuda"
    model = whisperx.load_model(
        modelname,
        device,
        compute_type=compute_type,
        asr_options={"suppress_numerals": True},
        language=lang,
    )
    align_model = whisperx.load_align_model(language_code=lang, device=device)

    def safe_decode(row):
        try:
            transcription, word_boundaries = empheval.decode_whisperx(
                row, model, align_model
            )
            return pd.Series(
                {
                    "transcription": transcription,
                    "word_boundaries": word_boundaries,
                    "skip_reason": row.get("skip_reason"),
                }
            )
        except Exception as exc:
            warnings.warn(
                f"Skipping audio file {row['tgt_audiopath']} during WhisperX decoding: {exc}"
            )
            return pd.Series(
                {
                    "transcription": "",
                    "word_boundaries": [],
                    "skip_reason": f"transcription_error: {type(exc).__name__}",
                }
            )

    decoded = valid_df.progress_apply(safe_decode, axis=1)
    df.loc[decoded.index, "transcription"] = decoded["transcription"]
    df.loc[decoded.index, "word_boundaries"] = decoded["word_boundaries"]
    df.loc[decoded.index, "skip_reason"] = decoded["skip_reason"]

    transcribe_failures = int(
        decoded["skip_reason"]
        .fillna("")
        .astype(str)
        .str.startswith("transcription_error")
        .sum()
    )
    if transcribe_failures > 0:
        print(f"Rows skipped due to WhisperX decode errors: {transcribe_failures}")

    return df


def get_emphasis(df, emph_model_path):
    print("2. Getting emphasis classification")

    df, _ = annotate_missing_audio(df, verbose=False)
    df = _init_object_column(df, "emph_words", list)
    df = _init_object_column(df, "tokenized_sentence", list)

    skip_mask = df["skip_reason"].fillna("").astype(str) != ""
    skipped_count = int(skip_mask.sum())
    if skipped_count > 0:
        print(f"Rows skipped before emphasis classification: {skipped_count}")

    valid_df = df.loc[~skip_mask].copy()
    if len(valid_df) == 0:
        print("No valid rows left for emphasis classification.")
        return df

    emph_model = Wav2Vec2ForAudioFrameClassification.from_pretrained(emph_model_path)

    def safe_get_emphasized_words_row(row):
        audio_file = row["tgt_audiopath"]
        word_boundaries = row["word_boundaries"]
        try:
            pred, emph_boundaries = emphclass_utils.infer_audio(audio_file, emph_model)
            emph_words, tokenized_sentence = empheval.find_emphasized_words_indices(
                word_boundaries,
                emph_boundaries,
                threshold=0.5,
            )
            return pd.Series(
                {
                    "emph_words": emph_words,
                    "tokenized_sentence": tokenized_sentence,
                    "skip_reason": row.get("skip_reason"),
                }
            )
        except Exception as exc:
            warnings.warn(
                f"Skipping audio file {audio_file} during emphasis inference: {exc}"
            )
            return pd.Series(
                {
                    "emph_words": [],
                    "tokenized_sentence": [],
                    "skip_reason": f"emphasis_error: {type(exc).__name__}",
                }
            )

    emphasized = valid_df.progress_apply(safe_get_emphasized_words_row, axis=1)
    df.loc[emphasized.index, "emph_words"] = emphasized["emph_words"]
    df.loc[emphasized.index, "tokenized_sentence"] = emphasized["tokenized_sentence"]
    df.loc[emphasized.index, "skip_reason"] = emphasized["skip_reason"]

    emphasis_failures = int(
        emphasized["skip_reason"]
        .fillna("")
        .astype(str)
        .str.startswith("emphasis_error")
        .sum()
    )
    if emphasis_failures > 0:
        print(f"Rows skipped due to emphasis inference errors: {emphasis_failures}")

    return df


def align(df, simalign_method="itermax"):
    print("3. Getting target emphasis indices (by performing translation alignment)")

    df, _ = annotate_missing_audio(df, verbose=False)
    df = _init_object_column(df, "tgt_emphasis", list)
    df = _init_object_column(df, "translation_alignment", list)

    skip_mask = df["skip_reason"].fillna("").astype(str) != ""
    skipped_count = int(skip_mask.sum())
    if skipped_count > 0:
        print(f"Rows skipped before alignment: {skipped_count}")

    valid_df = df.loc[~skip_mask].copy()
    if len(valid_df) == 0:
        print("No valid rows left for alignment.")
        return df

    translation_aligner = SentenceAligner(
        model="bert", token_type="bpe", matching_methods="mai"
    )
    aligned = valid_df.progress_apply(
        lambda row: empheval.find_tgt_words_for_row(
            row,
            aligner=translation_aligner,
            simalign_method=simalign_method,
        ),
        axis=1,
    )
    tgt_emphasis_series = pd.Series(
        [result[0] for result in aligned],
        index=valid_df.index,
        dtype="object",
    )
    translation_alignment_series = pd.Series(
        [result[1] for result in aligned],
        index=valid_df.index,
        dtype="object",
    )
    df.loc[valid_df.index, "tgt_emphasis"] = tgt_emphasis_series
    df.loc[valid_df.index, "translation_alignment"] = translation_alignment_series
    return df


def process_or_load(df, tmp_dir, filename, process_func, *args, **kwargs):
    filepath = os.path.join(tmp_dir, filename)

    if os.path.exists(filepath):
        print(f"Using temporary file {filepath} from previous run")
        df = pd.read_json(filepath, orient="records", lines=True)
    else:
        df = process_func(df, *args, **kwargs)
        df.to_json(filepath, orient="records", lines=True)

    return df


def main():
    """
    This script is used for evaluation. It can be executed as follows:
    python evaluate.py evaluations/topline_emphasis_small/input.json evaluations/topline_emphasis_small

    The input DataFrame must contain the following columns:

    - 'src_sentence': The source sentence.
    - 'gold_emphasis': The gold standard for emphasis.
    - 'tgt_audiopath': The path to the target audio file.
    - 'id': An identifier to keep track of the data.
    - 'tgt_lang': The language code of the target utterance. This is used to prevent decoding in the wrong language which can cause problems in alignment afterwards (both forced and target).

    """

    parser = argparse.ArgumentParser(
        description="Runs EmphAssess, the evaluation of emphasis for speech-to-speech models e.g. : python evaluate.py <DF_MODEL> <OUTPUT_DIR>"
    )

    parser.add_argument(
        "df_filename", type=str, help="Path to the input DataFrame file in json format."
    )
    parser.add_argument(
        "output_dir",
        help="Directory to save the output DataFrame, results, and potential temporary files.",
    )
    parser.add_argument(
        "emph_model_path",
        help="Path to the directory containing the emphasis classifier model.",
    )
    parser.add_argument(
        "--use_tmp",
        action="store_true",
        help="Use the latest temporary dataset if it exists in the output_dir/tmp directory. This is useful if the script was previously interrupted.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output files if they already exist.",
    )
    parser.add_argument(
        "--simalign_method",
        choices=["mwmf", "inter", "itermax"],
        default="itermax",
        help="Method to use for simalign. Options are 'mwmf', 'inter', and 'itermax'. Default is 'itermax'.",
    )
    parser.add_argument(
        "--whispermodel_name",
        choices=["small", "medium", "large", "large-v2"],
        default="large-v2",
        help="Name of the whisper model to use. Options are 'small', 'medium', 'large', and 'large-v2'. Default is 'large-v2'.",
    )

    args = parser.parse_args()

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    if not os.path.exists(args.emph_model_path):
        raise ValueError(
            "Emphasis classifier model path {} does not exist".format(
                args.emph_model_path
            )
        )

    if (
        os.path.exists(os.path.join(args.output_dir, "result_df.json"))
        or os.path.exists(os.path.join(args.output_dir, "results.txt"))
        or os.path.exists(os.path.join(args.output_dir, "args.txt"))
    ):
        if args.overwrite:
            print("Overwriting existing files in {}".format(args.output_dir))
        else:
            print("Output files already exist in {}. Skipping.".format(args.output_dir))
            sys.exit()

    file_extension = os.path.splitext(args.df_filename)[1].lower()

    if file_extension == ".json":
        df = pd.read_json(args.df_filename, orient="records", lines=True)
    elif file_extension == ".pkl":
        df = pd.read_pickle(args.df_filename)
    else:
        raise ValueError(
            "Unsupported file type. The file must be a .json or .pkl file."
        )

    df, missing_mask = annotate_missing_audio(df, verbose=True)
    total_missing = int(missing_mask.sum())

    tmp_dir = os.path.join(args.output_dir, "tmp")
    if not os.path.exists(tmp_dir):
        os.makedirs(tmp_dir)

    df = process_or_load(
        df,
        tmp_dir,
        "df_post1.json",
        batch_transcribe_whisperx,
        modelname=args.whispermodel_name,
    )
    df = process_or_load(
        df, tmp_dir, "df_post2.json", get_emphasis, args.emph_model_path
    )
    df = process_or_load(
        df, tmp_dir, "df_post3.json", align, simalign_method=args.simalign_method
    )

    skipped_count = (
        int(df["skip_reason"].fillna("").astype(str).ne("").sum())
        if "skip_reason" in df.columns
        else total_missing
    )
    print(
        f"4. Calculating metrics (rows scored as zero due to skipped audio/errors: {skipped_count})"
    )
    df, averaged_metrics = empheval.get_averaged_metrics(df)
    overall_metrics = empheval.get_overall_metrics(df)
    print(
        "----- \n Overall metrics \n Precision: {0:.4f}, Recall: {1:.4f}, F1 Score: {2:.4f} \n".format(
            overall_metrics["Precision"],
            overall_metrics["Recall"],
            overall_metrics["F1 Score"],
        )
    )
    print(
        "------ \n Averaged metrics \n Precision: {0:.4f}, Recall: {1:.4f}, F1 Score: {2:.4f} \n".format(
            averaged_metrics["Precision"],
            averaged_metrics["Recall"],
            averaged_metrics["F1 Score"],
        )
    )

    df.to_json(
        os.path.join(args.output_dir, "result_df.json"), orient="records", lines=True
    )

    with open(os.path.join(args.output_dir, "args.txt"), "w") as f:
        for arg in vars(args):
            f.write("{}: {}\n".format(arg, getattr(args, arg)))
        f.write(f"skipped_rows: {skipped_count}\n")
    with open(os.path.join(args.output_dir, "results.txt"), "w") as f:
        f.write(
            "Overall metrics \n Precision: {0:.4f}, Recall: {1:.4f}, F1 Score: {2:.4f} \n".format(
                overall_metrics["Precision"],
                overall_metrics["Recall"],
                overall_metrics["F1 Score"],
            )
        )
        f.write(
            "Averaged metrics \n Precision: {0:.4f}, Recall: {1:.4f}, F1 Score: {2:.4f} \n".format(
                averaged_metrics["Precision"],
                averaged_metrics["Recall"],
                averaged_metrics["F1 Score"],
            )
        )
        f.write(f"Skipped rows scored as zero: {skipped_count}\n")

    print("Results are saved in {}".format(args.output_dir))

    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    main()

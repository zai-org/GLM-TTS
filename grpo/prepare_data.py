# Copyright (c) 2025 Zhipu AI Inc (authors: CogAudio Group Members)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import json
from pathlib import Path
import random

def get_syn_text():
    lines = Path("grpo/data/sample_syn_text.txt").read_text(encoding="utf-8").splitlines()
    syn_texts = []
    for idx, line in enumerate(lines):
        emo_tag = 6
        text_id = 'sample-6-'+str(idx)
        syn_texts.append((text_id, line.strip(), emo_tag))
    return syn_texts
    
def split_text(syn_texts):
    from cosyvoice.utils.frontend_utils import split_hard, split_into_min_sentence
    
    split_sentences = []
    for uttid, syn_text, emotion in syn_texts:
        min_sentences, at_least_one_sentence = split_into_min_sentence(syn_text, 30)
        sentence_x_units = split_hard(min_sentences, 60)
        res = [''.join(units) for units in sentence_x_units]
        res = [i for i in res if len(i)>4]
        # split_sentences.extend(res)
        for i, sentence in enumerate(res):
            split_sentences.append((uttid+'_'+str(i).zfill(2), sentence, emotion))
    return split_sentences


def prepare_data(prompts, feature_root, output_dir):
    syn_texts = split_text(get_syn_text())
    with prompts.open(encoding="utf-8") as fin:
        items = [json.loads(line) for line in fin if line.strip()]
    if not items or not syn_texts:
        raise ValueError("Expected at least one prompt and one synthesis sentence")

    random.shuffle(syn_texts)
    random.shuffle(items)
    output_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(syn_texts), 1000):
        out_jsonl = output_dir / f"{start // 1000}.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as fout:
            for i, (uttid, syn_text, emotion) in enumerate(syn_texts[start:start + 1000], start):
                item = items[i % len(items)]
                # jsonl_generate saves all three arrays under the input utterance ID.
                prompt_id = str(item.get("uttid", Path(item["prompt_speech"]).stem))
                filename = prompt_id if prompt_id.endswith(".npy") else prompt_id + ".npy"
                row = {
                    "uttid": prompt_id + "--" + uttid,
                    "prompt_text": item["prompt_text"],
                    "prompt_speech": item["prompt_speech"],
                    "syn_text": syn_text,
                    "emotion": emotion,
                }
                for feature in ("prompt_speech_token", "embedding", "prompt_speech_feat"):
                    row[feature] = str(feature_root / feature / filename)
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"输出文件: {out_jsonl}")
    print(f"共输出数据 {len(syn_texts)} 条, item池大小 {len(items)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=Path, default=Path("examples/corner.jsonl"))
    parser.add_argument("--feature-root", type=Path, default=Path("grpo/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("grpo/data"))
    args = parser.parse_args()
    if not args.prompts.is_file():
        parser.error(f"Missing {args.prompts}. Pass the input JSONL used for inference with --prompts")
    prepare_data(args.prompts, args.feature_root, args.output_dir)

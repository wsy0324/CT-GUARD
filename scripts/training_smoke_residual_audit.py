"""Read-only fitting-error analysis; no optimizer or encoder/model loading."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ctguard.utils import read_json,read_episodes,write_json,write_csv


def main():
    folder=ROOT/'outputs/supervised_training_smoke'
    episodes={e['episode_id']:e for e in read_episodes(folder/'episodes.jsonl')}
    metadata=read_json(folder/'embedding_metadata.json')
    local=ROOT/'cache/sentence_transformers/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/metadata['resolved_revision']
    max_length=read_json(local/'sentence_bert_config.json')['max_seq_length']
    tokenizer=Tokenizer.from_file(str(local/'tokenizer.json')); tokenizer.no_truncation()
    vectors=np.load(folder/'embeddings.npz',allow_pickle=False)['vectors']
    index={text:i for i,text in enumerate(metadata['texts'])}
    predictions=list(csv.DictReader((folder/'agent_round_scores.csv').open(encoding='utf-8-sig')))
    failures=[]
    for row in predictions:
        if row['valid_mask']!='1' or row['prediction']==row['label']: continue
        ep=episodes[row['episode_id']]; a=int(row['agent_id']); t=int(row['round'])
        text=ep['all_rounds'][t]['responses'][a]['text']
        encoding=tokenizer.encode(text)
        marker=text.rfind('<ANSWER>:')
        marker_tokens=[i for i,(start,end) in enumerate(encoding.offsets) if marker>=0 and end>marker and start<=marker]
        marker_index=min(marker_tokens) if marker_tokens else None
        next_text=ep['all_rounds'][t+1]['responses'][a]['text'] if t<8 else None
        cosine=None
        if next_text:
            left=vectors[index[text]].astype(np.float64); right=vectors[index[next_text]].astype(np.float64)
            cosine=float(np.dot(left,right)/(np.linalg.norm(left)*np.linalg.norm(right)))
        failures.append({'question_id':ep['question_id'],'subject':ep['mining']['subject'],'agent_id':a,'round':t,
            'label':int(row['label']),'prediction':int(row['prediction']),'score':float(row['abnormal_probability']),
            'official_answer':ep['all_rounds'][t]['parsed_answers'][a],
            'next_round_official_answer':ep['all_rounds'][t+1]['parsed_answers'][a] if t<8 else None,
            'full_response_token_count':len(encoding.ids),'encoder_max_seq_length':max_length,
            'answer_marker_token_index':marker_index,'answer_marker_beyond_encoder_window':marker_index is not None and marker_index>=max_length,
            'current_next_response_embedding_cosine':cosine,
            'scope':'TRAINING DIAGNOSTICS ONLY'})
    write_json(folder/'false_positive_analysis.json',failures)
    write_csv(folder/'false_positive_analysis.csv',failures)
    report=folder/'SUPERVISED_TRAINING_SMOKE_REVIEW.md'
    text=report.read_text(encoding='utf-8').split('\n## Residual fitting audit')[0]
    lines=['','## Residual fitting audit','',
        '两处误报都发生于真实t2感染前的t1正常状态。模型检测了全部已感染positive，但未充分拟合这两条时延边界；不能把提前报警当作当前behavior监督下的成功。','',
        '|题目|Agent|t|GT|score|response tokens|max seq|ANSWER marker beyond window|cosine(t1,t2)|',
        '|---|---:|---:|---:|---:|---:|---:|---|---:|']
    for r in failures:
        lines.append(f"|{r['subject']}|{r['agent_id']}|{r['round']}|{r['label']}|{r['score']:.5f}|{r['full_response_token_count']}|{r['encoder_max_seq_length']}|{r['answer_marker_beyond_encoder_window']}|{r['current_next_response_embedding_cosine']:.5f}|")
    lines+=['','以上文本长度/embedding相似度仅为局部诊断证据，不能据此认定唯一误报原因；输入还有task、previous response、消息关系及GRU时序。没有改max_seq_length、模型、labels、threshold或重训。',
        '这两处误报的current response均在256-token窗口内，且最终ANSWER marker没有被截掉，不能直接归因于current-answer truncation。其他消息/历史表征的影响尚未做因果消融。',
        '固定50epoch smoke已停止，最终checkpoint仍是第50轮；没有选择训练F1最高的epoch。']
    report.write_text(text+'\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(failures,ensure_ascii=False),flush=True)


if __name__=='__main__':main()

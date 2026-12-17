import os
os.environ.update(USE_TF='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from pathlib import Path
import json
from decimal import Decimal, ROUND_HALF_UP
def pct(correct,n):return str((Decimal(correct)*100/Decimal(n)).quantize(Decimal("0.01"),rounding=ROUND_HALF_UP))+"%"
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer,AutoModel
from sklearn.preprocessing import StandardScaler,normalize
BASE=Path(__file__).resolve().parent.parent
OLD=Path('D:/Issue/2024_2025/big article/design/投稿/Briefings in Bioinformatics/返修')
T=['blood','brain','breast','cervix','liver','lung','prostate','skin']
def main():
    torch.set_num_threads(2);root=BASE;out=BASE/'epoch30_20each'
    train=pd.read_csv(root/'train.csv');test=pd.read_csv(root/'test_original_multilabel.csv')
    frames={}
    for name in ['MLP_only','Prefix_MLP']:
        assert (out/name/'complete.json').exists()
        d=pd.read_csv(out/name/'candidates.csv');assert len(d)==160 and d.groupby('tissue').size().eq(20).all()
        frames[name,'epoch30_20each']=d
    seqs=list(dict.fromkeys(train.sequence.tolist()+test.sequence.tolist()+sum([d.sequence.tolist() for d in frames.values()],[])))
    tok=AutoTokenizer.from_pretrained('E:/huggingface/esm2_t6_8M_UR50D',local_files_only=True)
    model=AutoModel.from_pretrained('E:/huggingface/esm2_t6_8M_UR50D',local_files_only=True).eval();lookup={}
    with torch.inference_mode():
        for i in range(0,len(seqs),32):
            ss=seqs[i:i+32];x=tok(ss,padding=True,return_tensors='pt',return_special_tokens_mask=True)
            mask=(x.attention_mask.bool()&~x.pop('special_tokens_mask').bool()).unsqueeze(-1)
            h=model(**x).last_hidden_state;lookup.update(zip(ss,((h*mask).sum(1)/mask.sum(1)).numpy()))
    np.savez_compressed(out/'evaluation_embeddings.npz',sequences=seqs,embeddings=np.stack([lookup[s] for s in seqs]))
    X=lambda d:np.stack([lookup[s] for s in d.sequence]);scaler=StandardScaler().fit(X(train));Z=lambda d:normalize(scaler.transform(X(d)))
    centers={}
    for name,d,col in [('Training',train,'labels'),('Test',test,'target8_tissues')]:
        y=np.array([[int(t in s.split(';')) for t in T] for s in d[col]]);w=y/y.sum(1,keepdims=True)
        centers[name]=normalize((w.T@Z(d))/w.sum(0)[:,None])
    summary=[]
    for (name,batch),d in frames.items():
        want=np.array([T.index(t) for t in d.tissue]);row=dict(model=name,batch=batch,n=len(d))
        for ref,c in centers.items():
            pred=(Z(d)@c.T).argmax(1);d[ref+'_nearest_tissue']=[T[i] for i in pred]
            row[ref+'_correct']=int((pred==want).sum());row[ref+'_agreement']=float((pred==want).mean())
            cm=np.zeros((8,8),int);np.add.at(cm,(want,pred),1)
            pd.DataFrame(cm,index=T,columns=T).to_csv(out/name/(batch+'_'+ref+'_confusion.csv'))
        d.to_csv(out/name/(batch+'_predictions.csv'),index=False);summary.append(row)
    pd.DataFrame(summary).to_csv(out/'agreement_results.csv',index=False)
    (out/'agreement_results.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    lines=['# epoch30 agreement','', '两个epoch30模型分别生成每组织20条，使用相同seed1042–1061及长度计划，无筛选。MLP only使用已有epoch30权重；Prefix + MLP模型从epoch20恢复优化器和随机状态续训至epoch30。参考质心及ESM2计算方法与上次一致。','']
    for batch,label in [('epoch30_20each','epoch30：每组织20条，共160条/模型')]:
        lines+=['## '+label,'','| Configuration | Test agreement | Training agreement |','|---|---:|---:|']
        for r in summary:
            if r['batch']==batch:lines.append(f'| {r["model"]} | {pct(r["Test_correct"],r["n"])} ({r["Test_correct"]}/{r["n"]}) | {pct(r["Training_correct"],r["n"])} ({r["Training_correct"]}/{r["n"]}) |')
        lines+=['']
    lines+=['agreement表示生成指定组织与ESM2最近参考组织质心的一致率，不是实验活性准确率。模型原始权重未改变；与epoch20新增批次使用相同种子及长度计划，不对生成序列去重或补采样。']
    (out/'结果说明.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(summary),flush=True)
if __name__=='__main__':main()

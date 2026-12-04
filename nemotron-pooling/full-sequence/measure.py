import argparse,json,time,statistics,random
from pathlib import Path
import numpy as np
from reproduce import load_example,summarize,min_cosine,encode_server,MODEL
from transformers import AutoTokenizer
args=argparse.Namespace(url='http://127.0.0.1:30351',served_model=MODEL)
root=Path('/workspace/pr55005-a3')
texts,published=load_example(root/'model/README.md')
golden=np.load(root/'cuda-reference.npz')['vectors']
def encode(xs):return encode_server(args,xs)
def timed(xs):
    start=time.perf_counter_ns()
    result=encode(xs)
    return (time.perf_counter_ns()-start)/1e6,result
modes={'packed':encode(texts),'reversed':encode(texts[::-1])[::-1],'singleton':np.vstack([encode([x]) for x in texts])}
accuracy={}
for name,v in modes.items():
    a=summarize(v,published)
    a['cosine']=min_cosine(v,golden)
    a['error_score']=float(np.abs(v[:4]@v[4:].T-golden[:4]@golden[4:].T).max())
    a['embedding_max_abs']=float(np.abs(v-golden).max())
    accuracy[name]=a
tokenizer=AutoTokenizer.from_pretrained(root/'model')
equal=['query: '+'device '*125+'sample '+str(i) for i in range(8)]
lengths=[len(tokenizer(x)['input_ids']) for x in equal]
assert len(set(lengths))==1
cases={'mixed8':texts,'equal8':equal,'single':[equal[0]]}
out=Path(__import__('sys').argv[1])
timings={name:[] for name in cases}
for _ in range(3):
    for xs in cases.values():encode(xs)
rng=random.Random(1469)
for _ in range(15):
    order=list(cases);rng.shuffle(order)
    for name in order:
        ms,_=timed(cases[name]);timings[name].append(ms)
result={'accuracy':accuracy,'equal_tokens':lengths,'samples_ms':timings,'median_ms':{k:statistics.median(v) for k,v in timings.items()}}
out.write_text(json.dumps(result,indent=2))
print(out,result['median_ms'],flush=True)

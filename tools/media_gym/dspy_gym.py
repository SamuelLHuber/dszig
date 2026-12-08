#!/usr/bin/env python3
"""Small DSPy comparison runner for the concurrent vision media gym."""
import argparse, base64, hashlib, json, multiprocessing, statistics, threading, time, tracemalloc
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import dspy

class VisionSignature(dspy.Signature):
    """Answer with exactly ok."""
    question: str = dspy.InputField()
    photo: dspy.Image = dspy.InputField()
    answer: str = dspy.OutputField()


class Server(ThreadingHTTPServer):
    request_queue_size=256
    daemon_threads=True

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*_): pass
    def do_POST(self):
        length=int(self.headers.get('Content-Length','0'))
        left=length
        while left:
            chunk=self.rfile.read(min(1024*1024,left))
            if not chunk: break
            left-=len(chunk)
        content="[[ ## answer ## ]]\nok\n\n[[ ## completed ## ]]\n"
        if self.path.endswith('/responses'):
            payload={"id":"resp-gym","object":"response","created_at":0,"model":"media-gym","output":[],"output_text":content,"status":"completed","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}
        else:
            payload={"id":"chatcmpl-gym","object":"chat.completion","created":0,"model":"media-gym","choices":[{"index":0,"message":{"role":"assistant","content":content},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}
        body=json.dumps(payload,separators=(',',':')).encode()
        self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)

def median(xs): return statistics.median(xs) if xs else 0

def serve(port_pipe):
    server=Server(('127.0.0.1',0),Handler)
    port_pipe.send(server.server_port)
    port_pipe.close()
    server.serve_forever()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('base_url'); p.add_argument('image'); p.add_argument('counts'); p.add_argument('reps',type=int)
    args=p.parse_args()
    server_process=None
    if args.base_url=='local':
        parent_pipe,child_pipe=multiprocessing.Pipe()
        server_process=multiprocessing.Process(target=serve,args=(child_pipe,),daemon=True)
        server_process.start()
        args.base_url=f'http://127.0.0.1:{parent_pipe.recv()}/v1'
        parent_pipe.close()
    raw=open(args.image,'rb').read(); encoded=base64.b64encode(raw).decode('ascii')
    counts=[int(x) for x in args.counts.split(',') if x]
    lm=dspy.LM('openai/media-gym',engine='lm15',model_type='chat',api_base=args.base_url,api_key='bench',cache=False,num_retries=0,timeout=30,max_tokens=None,temperature=None)
    with dspy.context(lm=lm,adapter=dspy.ChatAdapter()):
        predictor=dspy.Predict(VisionSignature)
        warm=predictor(question='Reply ok.',photo=dspy.Image('data:image/png;base64,'+encoded))
        if warm.answer!='ok': raise RuntimeError(warm.answer)
    lock=threading.Lock()
    def call(_):
        image=dspy.Image('data:image/png;base64,'+encoded)
        with dspy.context(lm=lm,adapter=dspy.ChatAdapter()):
            out=predictor(question='Reply ok.',photo=image)
        if out.answer!='ok': raise RuntimeError(out.answer)
        return len(out.answer)
    results=[]
    for count in counts:
        times=[]; peaks=[]
        for _ in range(args.reps):
            tracemalloc.start()
            start=time.perf_counter()
            with ThreadPoolExecutor(max_workers=16) as pool:
                vals=list(pool.map(call,range(count)))
            times.append(time.perf_counter()-start)
            _,peak=tracemalloc.get_traced_memory(); peaks.append(peak); tracemalloc.stop()
            if vals!=[2]*count: raise RuntimeError('unexpected answer')
        sec=median(times)
        results.append({'count':count,'calls':count*args.reps,'media_bytes_per_call':len(raw),'total_seconds':times,'heap_peak_bytes':peaks,'median_seconds':sec,'median_heap_peak_bytes':median(peaks),'calls_per_second':count/sec if sec else 0,'media_mib_per_second':(count*len(raw)/2**20)/sec if sec else 0})
    if server_process:
        server_process.terminate(); server_process.join(timeout=2)
    print(json.dumps({'runtime':'dspy','workers':16,'results':results},indent=2))
if __name__=='__main__': main()

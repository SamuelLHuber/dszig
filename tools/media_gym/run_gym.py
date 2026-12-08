#!/usr/bin/env python3
"""Run DSZig's concurrent multimodal stress harness against a local server."""
import argparse, datetime, hashlib, json, os, platform, statistics, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Server(ThreadingHTTPServer):
    request_queue_size=256
    daemon_threads=True

class State:
    def __init__(self): self.lock=threading.Lock(); self.requests=[]
    def add(self,n,d):
        with self.lock: self.requests.append({"bytes":n,"sha256":d})
    def snapshot(self):
        with self.lock: return list(self.requests)
STATE=State()

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*_): pass
    def do_POST(self):
        length=int(self.headers.get('Content-Length','0')); left=length; digest=hashlib.sha256()
        while left:
            chunk=self.rfile.read(min(1024*1024,left))
            if not chunk: break
            left-=len(chunk)
        STATE.add(length,digest.hexdigest())
        content="[[ ## answer ## ]]\nok\n\n[[ ## completed ## ]]\n"
        if self.path.endswith('/responses'):
            payload={"id":"resp-gym","object":"response","created_at":0,"model":"media-gym","output":[],"output_text":content,"status":"completed","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}
        else:
            payload={"id":"chatcmpl-gym","object":"chat.completion","created":0,"model":"media-gym","choices":[{"index":0,"message":{"role":"assistant","content":content},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}
        body=json.dumps(payload,separators=(',',':')).encode()
        self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)

def median(xs): return statistics.median(xs) if xs else 0

def main():
    p=argparse.ArgumentParser()
    p.add_argument('binary')
    p.add_argument('manifest')
    p.add_argument('--modes',default='vision,document,mixed')
    p.add_argument('--sizes',default='small,large')
    p.add_argument('--counts',default='1,5,10,20,30,40,50,100,200')
    p.add_argument('--reps',type=int,default=3)
    args=p.parse_args()
    server=Server(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    base=f'http://127.0.0.1:{server.server_port}/v1'
    errors=0
    out={'counts':args.counts.split(','),'reps':args.reps,'generated_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'machine':{'platform':platform.platform(),'machine':platform.machine(),'logical_cpus':os.cpu_count()},'cases':[]}
    try:
      for mode in args.modes.split(','):
       for size in args.sizes.split(','):
        before=len(STATE.snapshot())
        proc=subprocess.run([args.binary,base,args.manifest,mode,size,args.counts,str(args.reps)],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        if proc.returncode:
            errors+=1
            out['cases'].append({'mode':mode,'size_class':size,'error':proc.stderr[-2000:]})
            continue
        case=json.loads(proc.stdout)
        reqs=STATE.snapshot()[before:]
        wire=[r['bytes'] for r in reqs]
        case['server_request_count']=len(reqs)
        case['server_wire_bytes']={'min':min(wire) if wire else 0,'median':median(wire),'max':max(wire) if wire else 0,'total':sum(wire)}
        for result in case['results']:
            result['median_seconds']=median(result['total_seconds'])
            result['median_heap_peak_bytes']=median(result['heap_peak_bytes'])
            result['calls_per_second']=result['count']/result['median_seconds'] if result['median_seconds'] else 0
            result['media_mib_per_second']=(result['count']*result['media_bytes_per_call']/2**20)/result['median_seconds'] if result['median_seconds'] else 0
        out['cases'].append(case)
    finally:
      server.shutdown(); server.server_close(); thread.join(timeout=2)
    print(json.dumps(out,indent=2)+'\n')
    return 1 if errors else 0
if __name__=='__main__': sys.exit(main())

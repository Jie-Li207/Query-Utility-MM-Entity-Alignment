"""Observe external compute outside the timed workers, using one unmeasured core."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil


class IdleGuard:
    def __init__(self,out,observer):
        self.out=out
        self.process=psutil.Process()
        self.original_affinity=self.process.cpu_affinity()
        self.process.cpu_affinity([13])
        self.observer=observer
        self.log=out/"raw"/"isolation_events.jsonl"
        spec=importlib.util.spec_from_file_location("pynvml",observer)
        self.nvml=importlib.util.module_from_spec(spec)
        sys.modules["pynvml"]=self.nvml
        spec.loader.exec_module(self.nvml)
        self.nvml.nvmlInit()
        self.gpu=self.nvml.nvmlDeviceGetHandleByIndex(0)
        self.previous={}
        self.tick=time.time()
        self.sample()
        self.event("observer_ready",permitted_affinity=self.original_affinity,observer_affinity=[13],worker_affinity=[0,2])

    def event(self,name,**info):
        event=dict(time_unix=time.time(),event=name,**info)
        with self.log.open("a",encoding="utf8") as f:
            f.write(json.dumps(event)+"\n")
        print(name,info,flush=True)

    def sample(self):
        now=time.time()
        dt=now-self.tick
        own={self.process.pid}|{p.pid for p in self.process.children(recursive=True)}
        gpu_pids={p.pid for p in self.nvml.nvmlDeviceGetComputeRunningProcesses(self.gpu)}-own
        current={}
        activity=[]
        for p in psutil.process_iter(["pid","name"]):
            if p.pid in own:
                continue
            name=(p.info["name"] or "").lower()
            if not name.startswith(("python","vmmem","matlab","octave","rscript","julia","ffmpeg","blender","java")):
                continue
            try:
                t=p.cpu_times()
                try:
                    io=p.io_counters()
                    reads,writes=io.read_bytes,io.write_bytes
                except psutil.AccessDenied:
                    reads,writes=0,0
                entry=(t.user+t.system,reads,writes)
                old=self.previous.get(p.pid)
                if old is None and p.create_time()>=self.tick:
                    old=(0,0,0)
                current[p.pid]=entry
                if old is None or dt<=0:
                    continue
                cpu=(entry[0]-old[0])/dt
                read,write=entry[1]-old[1],entry[2]-old[2]
                if cpu>=.1 or (read+write)/dt>=1_000_000:
                    scripts=[Path(arg).name for arg in p.cmdline() if arg.endswith(".py")] if name.startswith("python") else []
                    activity.append(dict(pid=p.pid,name=name,scripts=scripts,cpu_cores=round(cpu,3),read_bytes=read,write_bytes=write))
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                continue
        self.previous=current
        self.tick=now
        if gpu_pids or activity:
            return dict(external_gpu_pids=sorted(gpu_pids),active_workers=activity,window_s=dt)
        return None

    def await_idle(self):
        clear=0
        reported=False
        while clear<5:
            time.sleep(1)
            busy=self.sample()
            if busy:
                if not reported:
                    self.event("waiting_for_idle",**busy)
                    reported=True
                clear=0
            else:
                clear+=1

    def stop(self,child):
        try:
            wrapper=psutil.Process(child.pid)
            descendants=wrapper.children(recursive=True)
            for p in reversed(descendants+[wrapper]):
                try:
                    p.terminate()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(descendants+[wrapper],timeout=5)
        except psutil.NoSuchProcess:
            pass
        child.wait()

    def exclude(self,since,config,reason):
        raw=self.out/"raw"
        folder=raw/("excluded_"+str(time.time_ns()))
        folder.mkdir()
        moved=[]
        for path in raw.glob("*__*"):
            if not path.is_file():
                continue
            if path.suffix==".part" or path.suffix==".tmp":
                affected=True
            else:
                v=json.loads(path.read_text())
                ended=v.get("end",{}).get("time_unix",path.stat().st_mtime)
                affected=ended>=since or ("samples_s" in v and not v.get("complete"))
            if affected:
                path.replace(folder/path.name)
                moved.append(path.name)
                if path.suffix==".json" and "samples_s" in v and len(v.get("sample_windows_unix",[]))==len(v["samples_s"]):
                    valid=[i for i,(_,end) in enumerate(v["sample_windows_unix"]) if end<since]
                    if valid:
                        v["samples_s"]=[v["samples_s"][i] for i in valid]
                        v["sample_windows_unix"]=[v["sample_windows_unix"][i] for i in valid]
                        v.setdefault("interruption_history",[]).append(dict(kept=len(valid),source=folder.name))
                        for key in ("complete","end","median_s","q25_s","q75_s","iqr_s"):
                            v.pop(key,None)
                        path.write_text(json.dumps(v))
        (folder/"exclusion.json").write_text(json.dumps(dict(config=config,last_clean_check=since,
                reason=reason,files=moved),indent=2))
        self.event("excluded_overlapping_stages",folder=folder.name,files=len(moved))

    def run(self,command):
        config=" ".join(command[4:])
        while True:
            self.await_idle()
            self.event("worker_start",config=config)
            last_clean=time.time()
            child=subprocess.Popen(command)
            interrupted=False
            while True:
                time.sleep(.8)
                busy=self.sample()
                if busy:
                    self.event("external_activity",config=config,**busy)
                    self.stop(child)
                    self.exclude(last_clean-1.,config,busy)
                    interrupted=True
                    break
                last_clean=time.time()
                rc=child.poll()
                if rc is not None:
                    if rc:
                        raise subprocess.CalledProcessError(rc,command)
                    return
            if interrupted:
                continue

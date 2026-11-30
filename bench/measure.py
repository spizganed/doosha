"""Run bench.py under a sampler and print CPU and RAM use of the process: peak and mean RSS, CPU time against wall time
(cores used on average), and the peak of the 1 s samples.
Usage: measure.py ENGINE [bench.py arguments]   (bench venv)
"""
import resource, subprocess, sys, threading, time
import psutil

proc = subprocess.Popen([sys.executable, "bench.py", *sys.argv[1:]])
p = psutil.Process(proc.pid)
rss, cores, last = [], [], None
t0 = time.time()
while proc.poll() is None:
    try:
        cpu = p.cpu_times(); now = time.time()
        used = cpu.user + cpu.system
        if last:
            cores.append((used - last[0]) / (now - last[1]))
        last = (used, now)
        rss.append(p.memory_info().rss / 1e6)
    except psutil.Error:
        break
    time.sleep(0.5)
wall = time.time() - t0
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
print(f"wall {wall:.1f} s, cpu {ru.ru_utime + ru.ru_stime:.1f} s = {(ru.ru_utime + ru.ru_stime) / wall:.2f} cores on average, "
      f"peak {max(cores) if cores else 0:.2f} cores; RAM peak {max(rss):.0f} MB (ru_maxrss {ru.ru_maxrss / 1024:.0f} MB), mean {sum(rss) / len(rss):.0f} MB")

"""Colab VM job: p307 fine-tune of v6, then both batches of loss arms, in one cell (cells queued with `colab exec` got lost).
Needs /content/arms.tar and /content/arms2.tar (code). The work runs detached; the cell only waits, to keep the kernel busy."""
import os, subprocess

RUN = r'''
cp job.log job_before_night.log; : > job.log
mkdir -p arms2 && tar xf arms2.tar -C arms2
J=/content/arms2/doosha/colab
python $J/decoder48_v6ft.py >> job.log 2>&1
env -u ARMS -u ARMS_TAR python $J/decoder48_arms.py >> job.log 2>&1
ARMS_TAR=arms2 ARMS='{"ft_v6_pump":"--pump 0.7","ft_v6_harm":"--harm 0.8","ft_v6_ph":"--pump 0.7 --harm 0.8"}' python $J/decoder48_arms.py >> job.log 2>&1
echo "ALL DONE" >> job.log
'''
subprocess.Popen(["bash", "-c", RUN], cwd="/content", start_new_session=True, env=dict(os.environ)).wait()

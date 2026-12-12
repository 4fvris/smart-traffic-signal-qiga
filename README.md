# Smart Traffic Signal Optimisation with a Quantum-Inspired Genetic Algorithm

This is my Final Year Project from Asia Pacific University. I wanted to find out whether a quantum-inspired genetic algorithm (QIGA) can time traffic lights better than the usual approaches, so I built a simulated four-way junction in SUMO and tested four ways of controlling it:

- **Fixed-time control** using Webster's method, which is how most real signals are timed today
- **A classical genetic algorithm (GA)** as the standard optimisation benchmark
- **A quantum-inspired genetic algorithm (QIGA)**, the method I was testing
- **A rolling-horizon adaptive controller** that re-plans the signal timings while traffic is running

Everything runs in Python, connected to the SUMO traffic simulator.


## The research vs the GUI

The repo has two parts, and it helps to know the difference:

**The experiment code is the actual research.** It runs 7 traffic scenarios, 10 independent runs per algorithm, and tests every result on 5 traffic patterns the algorithms never saw during training. That's over 100,000 simulations in total, and it took about two and a half hours on a 10-core machine. All the raw results are in the `results` folder.

**The GUI is a demo.** It runs one scenario with one traffic seed so you can watch the algorithms work, see the convergence chart update live, and open the junction in SUMO. Because it's a single short run, it won't reproduce the averages from the report, and that's expected.


## What I found

Results on held-out test traffic, compared with fixed-time control:

| Scenario type | GA | QIGA |
| --- | --- | --- |
| Steady traffic | 0.1% to 3.6% worse | 0.9% to 2.4% worse |
| Changing traffic | 2.6% to 6.8% better | 5.2% to 8.7% better |

![Training vs held-out test improvement](figures/ch5/fig_5_3_train_vs_test.png)

The main takeaways:

- **When traffic is steady, Webster's method is already close to optimal**, so neither algorithm could beat it on new traffic. This is what the theory predicts, and it confirmed my setup was working correctly.
- **When traffic changes during the day, both algorithms beat fixed-time control**, with QIGA reaching up to 8.7% on the hardest scenario.
- **QIGA's lead over GA wasn't statistically significant** (Wilcoxon signed-rank test), and when both were given the same number of simulations, GA usually got there faster. So QIGA works, but I couldn't show that it's better than a normal GA for this problem.
- **The adaptive controller made each decision in about 171 ms**, well within its 45-second re-planning window, so it's fast enough for real-time use.

I tested everything on separate traffic the algorithms hadn't seen. If I'd reported training results instead, I could have claimed up to 19.1%, but 8.7% is the honest number.


## How it's organised

```
src/          all the Python code (algorithms, simulation, GUI, experiments, statistics, figures)
network/      the junction model for SUMO
demand/       traffic for each of the 7 scenarios
config/       SUMO configuration files
results/      raw results from every run, plus the statistics report
figures/      every chart used in the report
```

Key files in `src`:

- `qiga.py` and `ga.py` – the two optimisation algorithms
- `fixed_time.py` – Webster's method
- `adaptive.py` – the rolling-horizon adaptive controller
- `experiment.py` – runs the full experiment campaign
- `stats.py` – the statistical tests
- `gui.py` – the demo app
- `config.py` – every setting in one place


## Running it

You need Windows, Python 3.12 and about 300 MB of downloads. SUMO installs through pip, so there's nothing else to set up.

**Quick way:** double-click `setup_windows.bat` once, then `run_gui.bat` to open the GUI.

**Manually:**

```
pip install -r requirements.txt
cd src
python gui.py
```

To re-run the full experiment campaign (this takes hours):

```
cd src
set N_PROC=4
python experiment.py
python stats.py
```

`SETUP_GUIDE.txt` has the full step-by-step guide, including troubleshooting and what every script does.


## Built with

Python, SUMO 1.27 (libsumo and TraCI), NumPy, SciPy, Matplotlib and Tkinter.


## About me

I'm Mohammed Faris Farook, a Computer Engineering graduate from Asia Pacific University, Malaysia. This project was supervised by Assoc. Prof. Ts. Dr. Sathish Kumar Selvaperumal.

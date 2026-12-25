# Product principles

What HUE is meant to stay. Drawn from the README and the benchmarks page.

1. **No settings.** `segment(X)` takes the data and nothing else. The number of states, a window length
   and a threshold are for HUE to find. A case that fails is a reason to improve the method, not to add
   a parameter.
2. **One equation.** The cuts, the number of states and the labels minimise a single code length. Avoid
   special rules that act outside it.
3. **Small and fast on a CPU.** About 500 lines of Python on numpy and numba. A new runtime dependency
   needs a strong reason.
4. **The same answer every time.** The result does not depend on the unit or offset of a channel, and
   repeating a call repeats the answer.
5. **Honest numbers.** The README says where other methods win and where HUE fails. Held-out data were
   run once with HUE frozen. Do not tune on them; if they are ever used for tuning, stop calling them
   held out.

Not goals today: streaming, and explaining what a state means.

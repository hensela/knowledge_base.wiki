## Type I vs Type II Errors

In a statistical hypothesis test, the null hypothesis $H_0$ is initially assumed to be true (e.g. "the treatment has no effect").
The purpose of the test is to attempt to provide sufficient evidence to justify rejecting $H_0$ in favor of $H_1$.

There are four possible outcomes of an experiment:

[[/images/type_I_II_errors.png|Type I vs Type II errors]]

The two error types are:
- Type I: $H_0$ was _falsely_ rejected \
  "There is no difference, but a difference was detected" 
- Type II: $H_0$ was _failed_ to be rejected \
  "There is a difference, but no difference was detected"


## Power Analysis

Power analysis is a fundamental aspect of experimental design.
They help ensure that studies are adequately powered to detect meaningful effects, leading to more robust and reliable findings.

There are 4 relevant parameters in a statistical hypothesis test.
Given a choice of statistical test (e.g. t-test, z-test, ANOVA,...) along with values for 3 of the 4 parameters, the suitable value for the 4th parameter can be calculated.

- **Minimal detectable effect (MDE):** 
  This refers to the minimal magnitude of the difference or relationship between variables in a population that the test is supposed to be able to detect. 
  This can be estimated from previous research, PoC studies, or based on theoretical considerations.

  Note that the value of the chosen effect size depends on which statistical test is used and its calculation may require an estimation of the standard deviation of the data.

- **Significance level ($\alpha$):** 
  This is the probability of rejecting the null hypothesis when it's true, i.e. the probability of a Type I error.
  For two-tailed tests (which test for an increase _or_ decrease in the success metric), $\frac{\alpha}{2}$ is assigned to each tail. 
  Commonly used levels are $\alpha \leq 0.05$.

- **Statistical Power ($1 - \beta$):**
  This is the probability of correctly rejecting the null hypothesis when it is false, i.e. $\beta$ is the probability of a Type II error.
  Typically, researchers aim for a power of $\geq 0.80$.

- **Sample size (n):**
  This is the number of observations in the experiment.
  Typically, researchers choose values for the other 3 parameters and estimate the sample size using a power analysis.


Here's an example of the probability distribution of the four different outcomes of a statistical test:

[[/images/hypothesis_tests.png|Hypothesis Tests]]

- There is a 5% <span style="color:red">($\alpha$)</span> probability of detecting at least a $\pm$ 10% (=MDE) change when none actually exists (Type I error).
- There is a 20% <span style="color:purple">($\beta$)</span> probability of not detecting at least a 10% increase, given that one actually exists (Type II error).
- There is a 95% ($1 - \alpha$) probability of correctly accepting $H_0$
- There is an 80% <span style="color:green">($1 - \beta$)</span> probability of correctly rejecting $H_0$


To execute power analyses with Python, the [statsmodels.stats.power](https://www.statsmodels.org/stable/stats.html#power-and-sample-size-calculations) module can be used.
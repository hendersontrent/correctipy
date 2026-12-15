# correctipy

Corrected test statistics for comparing machine learning models on
correlated samples

## Installation

You can install the stable version of `correctipy` from GitHub using:

``` python
 pip install git+https://github.com/hendersontrent/correctipy
```

## General purpose

Often in machine learning, we want to compare the performance of
different models to determine if one statistically outperforms another.
However, the methods used (e.g., data resampling, $k$-fold
cross-validation) to obtain these performance metrics (e.g.,
classification accuracy) violate the assumptions of traditional
statistical tests such as a $t$-test. The purpose of these methods is to
either aid generalisability of findings (i.e., through quantification of
error as they produce multiple values for each model instead of just
one) or to optimise model hyperparameters. This makes them invaluable,
but unusable with traditional tests, as [Dietterich
(1998)](https://pubmed.ncbi.nlm.nih.gov/9744903/) found that the
standard $t$-test underestimates the variance, therefore driving a high
Type I error. `correctipy` is a lightweight package that implements a
small number of corrected test statistics for cases when samples are not
independent (and therefore are correlated), such as in the case of
resampling, $k$-fold cross-validation, and repeated $k$-fold
cross-validation. These corrections were all originally proposed by
[Nadeau and Bengio
(2003)](https://link.springer.com/article/10.1023/A:1024068626366).
Currently, only cases where two models are to be compared are supported.

If you are interested in the version for R, please see [`correctR`](https://github.com/hendersontrent/correctR).

## Basic usage

`correctipy` is a lightweight package that implements a small number of corrected test statistics for cases when samples of two machine learning model metrics (e.g., classification accuracy) are not independent (and therefore are correlated), such as in the case of resampling and $k$-fold cross-validation. We demonstrate the basic functionality here using some trivial examples for the following corrected tests that are currently implemented in `correctipy`:

* Random subsampling
* $k$-fold cross-validation
* Repeated $k$-fold cross-validation

These corrections were all originally proposed by [Nadeau and Bengio (2003)](https://link.springer.com/article/10.1023/A:1024068626366) with additional representations in [Bouckaert and Frank (2004)](https://link.springer.com/chapter/10.1007/978-3-540-24775-3_3).

### Random subsampling correction

In random subsampling, the standard $t$-test inflates Type I error when used in conjunction with random subsampling due to an underestimation of the variance, as found by [Dietterich (1998)](https://pubmed.ncbi.nlm.nih.gov/9744903/). Nadeau and Bengio (2003) proposed a solution (which we implement as `resampled_ttest` in `correctipy`) in the form of:

<p align="center">
  <img src="docs/images/rss.svg" alt="Equation for random subsampling corrected test statistic"/>
</p>

where $n$ is the number of resamples (NOTE: $n$ is *not* sample size), $n_{1}$ is the number of samples in the training data, and $n_{2}$ is the number of samples in the test data. $\sigma^{2}$ is the variance estimate used in the standard paired $t$-test (which simply has $\frac{\sigma}{\sqrt{n}}$ in the denominator where $n$ is the sample size in this case).

### k-fold cross-validation correction

There is an alternate formulation of the random subsampling correction, devised in terms of the unbiased estimator $\rho$, discussed in [Corani et al. (2016)](https://link.springer.com/article/10.1007/s10994-017-5641-9) which we implement as `kfold_ttest` in `correctipy`:

<p align="center">
  <img src="docs/images/kcv.svg" alt="Equation for k-fold cross-validation corrected test statistic"/>
</p>

where $n$ is the number of resamples (i.e., the number of paired performance values, *not* the dataset sample size) and $\rho = \frac{1}{k}$ where $k$ is the number of folds in the $k$-fold cross-validation procedure. This formulation stems from the fact that Nadeau and Bengio (2003) proved there is no unbiased estimator, but it can be approximated with $\rho = \frac{1}{k}$.

### Repeated k-fold cross-validation correction

Repeated $k$-fold cross-validation is more complex than the previous case(s) as we now have $r$ repeats for every fold $k$. Bouckaert and Frank (2004) present a nice representation of the corrected test for this case which we implement as `repkfold_ttest` in `correctipy`:

<p align="center">
  <img src="docs/images/rkcv.svg" alt="Equation for k-fold cross-validation corrected test statistic"/>
</p>

## Setup

In the real world, we would have proper results obtained through fitting two models according to one or more of the procedures outlined above. For simplicity here, we are just going to simulate three datasets so we can get to the package functionality cleaner and easier. We are going to assume we are in a classification context and generate classification accuracy values. These values are purposefully egregious---we are going to (in the case of the random subsampling) just fix the train set sample size (`n1`) to 80 and the test set sample size (`n2`) to 20, and assume (using the same data) for the $k$-fold cross-validation correction that the same numbers were obtained on such a method. Again, the values are not important here, it is the corrections we are going to apply next that are crucial.

In the case of repeated $k$-fold cross-validation, take note of the column names. While your `data.frame` you pass in to `repkfold_ttest` can have more than the four columns specified here, it **must** contain at least these four with the exact corresponding names. The function explicitly searches for them. They are:

1. `"model"` --- contains a label for each of the two models to compare
2. `"values"` --- the numerical values of the performance metric (i.e., classification accuracy)
3. `"k"` --- which fold the values correspond to
4. `"r"` --- which repeat of the $k$-fold procedure the values correspond to

Each model should have one value for every combination of fold and repeat, so here we simulate 5-fold cross-validation repeated 3 times (15 values per model).

```python
import numpy as np
import pandas as pd

x = np.random.normal(0.6, 0.1, 30)
y = np.random.normal(0.4, 0.1, 30)

tmp = pd.DataFrame({'model':np.repeat([1, 2], 15),
                   'values':np.concatenate((np.random.normal(0.6, 0.1, 15), np.random.normal(0.4, 0.1, 15))),
                   'k':np.tile(np.arange(1, 6), 6),
                   'r':np.tile(np.repeat([1, 2, 3], 5), 2)
                  })
```

## Package functionality

We can fit all the corrections in one-line functions:

```python
from correctipy import resampled_ttest
from correctipy import kfold_ttest
from correctipy import repkfold_ttest

rss = resampled_ttest(x, y, 30, 80, 20) # Random subsampling
kcv = kfold_ttest(x, y, 30, 30) # k-fold cross-validation
rkcv = repkfold_ttest(tmp, 80, 20, 5, 3) # Repeated k-fold cross-validation
```

All the functions return a Pandas dataframe with two named columns: `"statistic"` (the $t$-statistic) and `"p_value"` (the associated $p$-value), meaning they can be easily integrated into complex machine pipelines. Here is an example for the `resampled_ttest` case:

```
   statistic   p_value
0   2.992216  0.005607
```

### One- and two-tailed tests

By default, all three functions perform a **two-tailed** test (`tailed="two"`). To perform a one-tailed test, set `tailed="one"` and use `greater` to specify which model is hypothesised to be greater. For `resampled_ttest` and `kfold_ttest`, `greater` is one of `"x"` or `"y"`; for `repkfold_ttest`, `greater` is one of the labels in the `"model"` column:

```python
resampled_ttest(x, y, 30, 80, 20, tailed="one", greater="x")
repkfold_ttest(tmp, 80, 20, 5, 3, tailed="one", greater=1)
```
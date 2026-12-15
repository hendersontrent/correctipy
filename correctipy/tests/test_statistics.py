import numpy as np
import pandas as pd
import pytest

from correctipy import resampled_ttest, kfold_ttest, repkfold_ttest


@pytest.fixture
def vectors():
    rng = np.random.default_rng(42)
    x = rng.normal(0.6, 0.1, 30)
    y = rng.normal(0.4, 0.1, 30)
    return x, y


@pytest.fixture
def rep_data():
    # One value per model for each of 2 folds x 2 repeats
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        'model': np.repeat([1, 2], 4),
        'values': np.concatenate((rng.normal(0.6, 0.1, 4), rng.normal(0.4, 0.1, 4))),
        'k': [1, 1, 2, 2] * 2,
        'r': [1, 2] * 4,
    })


@pytest.fixture
def fixed_vectors():
    x = np.array([0.81, 0.84, 0.80, 0.86, 0.83])
    y = np.array([0.80, 0.82, 0.80, 0.83, 0.82])
    return x, y


@pytest.fixture
def fixed_rep_data():
    return pd.DataFrame({
        'model': np.repeat([1, 2], 4),
        'values': [0.71, 0.74, 0.69, 0.77, 0.66, 0.70, 0.68, 0.71],
        'k': [1, 1, 2, 2] * 2,
        'r': [1, 2] * 4,
    })


# ---- shape parity with correctR (returns statistic + p_value) ----

def test_resampled_returns_two_columns(vectors):
    x, y = vectors
    out = resampled_ttest(x, y, n=30, n1=80, n2=20)
    assert list(out.columns) == ["statistic", "p_value"]
    assert out.shape == (1, 2)


def test_kfold_returns_two_columns(vectors):
    x, y = vectors
    out = kfold_ttest(x, y, n=30, k=30)
    assert list(out.columns) == ["statistic", "p_value"]
    assert out.shape == (1, 2)


def test_repkfold_returns_two_columns(rep_data):
    out = repkfold_ttest(rep_data, n1=80, n2=20, k=2, r=2)
    assert list(out.columns) == ["statistic", "p_value"]
    assert out.shape == (1, 2)


# ---- formulas match the published corrections ----

def test_resampled_formula(vectors):
    x, y = vectors
    d = x - y
    expected = np.mean(d) / np.sqrt(np.var(d, ddof=1) * (1/30 + 20/80))
    out = resampled_ttest(x, y, n=30, n1=80, n2=20)
    assert np.isclose(out.statistic[0], expected)


def test_kfold_formula(vectors):
    # Nadeau and Bengio / Corani et al.: 1/n + rho/(1 - rho), rho = 1/k
    x, y = vectors
    d = x - y
    expected = np.mean(d) / np.sqrt(np.var(d, ddof=1) * (1/30 + (1/30) / (1 - 1/30)))
    out = kfold_ttest(x, y, n=30, k=30)
    assert np.isclose(out.statistic[0], expected)


def test_kfold_equals_resampled_with_matching_split(fixed_vectors):
    # k-fold is random subsampling with n2/n1 = 1/(k - 1)
    x, y = fixed_vectors
    kcv = kfold_ttest(x, y, n=5, k=5)
    rss = resampled_ttest(x, y, n=5, n1=400, n2=100)
    assert np.isclose(kcv.statistic[0], rss.statistic[0])
    assert np.isclose(kcv.p_value[0], rss.p_value[0])


def test_repkfold_formula(rep_data):
    d = rep_data.loc[rep_data['model'] == 1, 'values'].to_numpy() - rep_data.loc[rep_data['model'] == 2, 'values'].to_numpy()
    expected = np.mean(d) / np.sqrt(np.var(d, ddof=1) * (1/4 + 20/80))
    out = repkfold_ttest(rep_data, n1=80, n2=20, k=2, r=2)
    assert np.isclose(out.statistic[0], expected)


# ---- results match correctR (golden values from correctR) ----

@pytest.mark.parametrize("func, kwargs, statistic, p_value", [
    ("resampled", dict(n=5, n1=80, n2=20), 1.83041726128972, 0.141159178562554),
    ("resampled", dict(n=5, n1=80, n2=20, tailed="one", greater="y"), -1.83041726128972, 0.929420410718723),
    ("kfold", dict(n=5, k=5), 1.83041726128972, 0.141159178562554),
    ("kfold", dict(n=5, k=5, tailed="one", greater="x"), 1.83041726128972, 0.0705795892812772),
])
def test_vector_tests_match_correctR(fixed_vectors, func, kwargs, statistic, p_value):
    x, y = fixed_vectors
    fn = resampled_ttest if func == "resampled" else kfold_ttest
    out = fn(x, y, **kwargs)
    assert np.isclose(out.statistic[0], statistic)
    assert np.isclose(out.p_value[0], p_value)


@pytest.mark.parametrize("kwargs, statistic, p_value", [
    (dict(), 2.6186146828319, 0.0790956993820552),
    (dict(tailed="one", greater=2), -2.6186146828319, 0.960452150308972),
])
def test_repkfold_matches_correctR(fixed_rep_data, kwargs, statistic, p_value):
    out = repkfold_ttest(fixed_rep_data, n1=80, n2=20, k=2, r=2, **kwargs)
    assert np.isclose(out.statistic[0], statistic)
    assert np.isclose(out.p_value[0], p_value)


# ---- tailed / greater behaviour ----

def test_two_tailed_is_double_smaller_one_tailed(vectors):
    x, y = vectors
    two = resampled_ttest(x, y, 30, 80, 20)
    one_x = resampled_ttest(x, y, 30, 80, 20, tailed="one", greater="x")
    one_y = resampled_ttest(x, y, 30, 80, 20, tailed="one", greater="y")
    assert np.isclose(one_x.p_value[0] + one_y.p_value[0], 1.0)
    assert np.isclose(two.p_value[0], 2 * min(one_x.p_value[0], one_y.p_value[0]))


def test_repkfold_one_tailed_greater_label(rep_data):
    one1 = repkfold_ttest(rep_data, 80, 20, 2, 2, tailed="one", greater=1)
    one2 = repkfold_ttest(rep_data, 80, 20, 2, 2, tailed="one", greater=2)
    assert np.isclose(one1.p_value[0] + one2.p_value[0], 1.0)


# ---- sum(d) == 0 edge case ----

def test_resampled_zero_difference():
    z = np.array([1.0, 2.0, 3.0])
    out = resampled_ttest(z, z, n=3, n1=80, n2=20)
    assert out.statistic[0] == 0 and out.p_value[0] == 1


# ---- missing values are ignored, as in correctR ----

def test_missing_values_are_ignored(fixed_vectors):
    x, y = fixed_vectors
    x_na, y_na = np.append(x, np.nan), np.append(y, 0.5)
    pd.testing.assert_frame_equal(kfold_ttest(x_na, y_na, n=5, k=5), kfold_ttest(x, y, n=5, k=5))
    pd.testing.assert_frame_equal(resampled_ttest(x_na, y_na, n=5, n1=80, n2=20), resampled_ttest(x, y, n=5, n1=80, n2=20))


# ---- repkfold_ttest data handling ----

def test_repkfold_does_not_depend_on_row_order(rep_data):
    ref = repkfold_ttest(rep_data, 80, 20, 2, 2)
    reorderings = [
        rep_data.sort_values("model", ascending=False),  # model 2 first
        rep_data.iloc[[4, 0, 1, 2, 3, 5, 6, 7]],  # model 2 first in only one fold-repeat combination
        rep_data.iloc[[7, 2, 5, 0, 6, 1, 3, 4]],  # any shuffle
    ]
    for data in reorderings:
        pd.testing.assert_frame_equal(repkfold_ttest(data, 80, 20, 2, 2), ref)


def test_repkfold_does_not_require_labels_1_to_k_and_1_to_r(rep_data):
    ref = repkfold_ttest(rep_data, 80, 20, 2, 2)
    relabelled = rep_data.assign(k=rep_data['k'] - 1, r=rep_data['r'] * 10)
    pd.testing.assert_frame_equal(repkfold_ttest(relabelled, 80, 20, 2, 2), ref)


def test_repkfold_unequal_values_in_a_cell(rep_data):
    with pytest.raises(ValueError, match="same number of values"):
        repkfold_ttest(rep_data.iloc[:7], 80, 20, 2, 2)  # one value missing
    with pytest.raises(ValueError, match="same number of values"):
        repkfold_ttest(pd.concat([rep_data, rep_data.iloc[[0]]]), 80, 20, 2, 2)  # one value extra


def test_repkfold_string_and_categorical_labels(rep_data):
    ref = repkfold_ttest(rep_data, 80, 20, 2, 2)
    chr_data = rep_data.assign(model=np.where(rep_data['model'] == 1, "A", "B"))
    pd.testing.assert_frame_equal(repkfold_ttest(chr_data, 80, 20, 2, 2), ref)

    cat_data = chr_data.assign(model=pd.Categorical(chr_data['model']))
    pd.testing.assert_frame_equal(repkfold_ttest(cat_data, 80, 20, 2, 2), ref)
    pd.testing.assert_frame_equal(
        repkfold_ttest(cat_data, 80, 20, 2, 2, tailed="one", greater="A"),
        repkfold_ttest(rep_data, 80, 20, 2, 2, tailed="one", greater=1),
    )


# ---- argument validation ----

def test_mismatched_lengths():
    with pytest.raises(ValueError):
        resampled_ttest(np.array([1.0, 2.0]), np.array([1.0]), n=2, n1=80, n2=20)


def test_invalid_tailed(vectors):
    x, y = vectors
    with pytest.raises(ValueError):
        resampled_ttest(x, y, 30, 80, 20, tailed="three")


def test_one_tailed_requires_greater(vectors, rep_data):
    x, y = vectors
    with pytest.raises(ValueError, match="greater"):
        kfold_ttest(x, y, 30, 30, tailed="one")
    with pytest.raises(ValueError, match="greater"):
        resampled_ttest(x, y, 30, 80, 20, tailed="one")
    with pytest.raises(ValueError, match="greater"):
        repkfold_ttest(rep_data, 80, 20, 2, 2, tailed="one")


def test_repkfold_requires_columns():
    bad = pd.DataFrame({"model": [1, 2], "values": [0.1, 0.2]})
    with pytest.raises(ValueError):
        repkfold_ttest(bad, 80, 20, 2, 2)

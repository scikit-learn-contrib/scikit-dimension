# SPDX-License-Identifier: BSD-3-Clause
import pytest
import numpy as np
import skdim

# import rpy2.robjects.packages as rpackages
# import rpy2.robjects.numpy2ri
# utils = rpackages.importr('utils')
# utils.install_packages('intrinsicDimension')
# utils.install_packages('ider')
# intdimr = rpackages.importr('intrinsicDimension')
# ider = intdimr = rpackages.importr('ider')
# rpy2.robjects.numpy2ri.activate()


@pytest.fixture
def data():
    X = np.zeros((30, 10))
    X[:, :5] = skdim.datasets.hyperBall(n=30, d=5, radius=1, random_state=0)
    return X


# test default and non-default parameters
def test_ess_results(data):
    x = skdim.id.ESS().fit_once(data)
    x2 = skdim.id.ESS(ver="b").fit_once(data)
    x3 = skdim.id.ESS(d=2).fit_once(data)

    #     rx=intdimr.essLocalDimEst(data)
    #     rx2=intdimr.essLocalDimEst(data,ver='b')
    #     rx3=intdimr.essLocalDimEst(data,d=2)
    #     rx_results = np.array([rx[0],rx[1],rx2[0],rx2[1],rx3[0],rx3[1]]).T
    rx_results = np.array(
        [[5.08681575, 0.88546915, 5.11274497, 0.371001, 5.06259738, 0.66653896,]]
    )

    assert np.allclose(
        np.array(
            [
                x.dimension_,
                x.essval_,
                x2.dimension_,
                x2.essval_,
                x3.dimension_,
                x3.essval_,
            ]
        ),
        rx_results,
    )


def test_mind_ml_results(data):
    #     all((skdim.id.MiND_ML(ver='MLk').fit(data).dimension_ == np.array(intdimr.dancoDimEst(data,k=20,D=10,ver='MIND_MLi')[0]),
    #          skdim.id.MiND_ML(ver='MLi').fit(data).dimension_ == np.array(intdimr.dancoDimEst(data,k=10,D=5,ver='MIND_MLk')[0])))
    assert all(
        (
            np.isclose(skdim.id.MiND_ML(ver="MLk").fit(data).dimension_, 3.696083548872364),
            skdim.id.MiND_ML(ver="MLi").fit(data).dimension_ == 4,
        )
    )


# def test_mom_results(data):
#    x = skdim.id.MOM()
#    x = skdim.id.MOM(k=5)


def test_lpca_results(data):
    #     assert all((skdim.id.lPCA().fit(data).dimension_         == intdimr.pcaLocalDimEst(data,ver='FO')[0][0],
    #            skdim.id.lPCA(ver='fan').fit(data).dimension_    == intdimr.pcaLocalDimEst(data,ver='fan')[0][0],
    #            skdim.id.lPCA(ver='maxgap').fit(data).dimension_ == intdimr.pcaLocalDimEst(data,ver='maxgap')[0][0]
    #           ))
    assert all(
        (
            skdim.id.lPCA().fit(data).dimension_ == 5,
            skdim.id.lPCA(ver="Fan").fit(data).dimension_ == 3,
            skdim.id.lPCA(ver="maxgap").fit(data).dimension_ == 5,
        )
    )


def test_lpca_center_participation_ratio():
    # Small example with a strong non-zero mean so that centering the data
    # (default) and not centering it give different eigenvalues (issue #14).
    from sklearn.decomposition import PCA

    X = np.array(
        [
            [10.0, 10.0, 0.0],
            [10.0, 9.0, 0.0],
            [9.0, 10.0, 1.0],
            [11.0, 10.0, 0.0],
            [10.0, 11.0, 0.0],
        ]
    )

    # (a) default behavior is unchanged: participation ratio from the eigenvalues
    # of the centered covariance matrix, i.e. sklearn PCA's explained_variance_.
    ev_centered = PCA().fit(X).explained_variance_
    pr_centered_expected = ev_centered.sum() ** 2 / (ev_centered ** 2).sum()
    pr_centered = skdim.id.lPCA(ver="participation_ratio").fit(X).dimension_
    assert np.isclose(pr_centered, pr_centered_expected)

    # (b) center=False uses the eigenvalues of X.T @ X without demeaning.
    # Independent hand computation via a symmetric eigensolver on X.T @ X.
    eig_uncentered = np.linalg.eigvalsh(X.T @ X)
    pr_uncentered_expected = eig_uncentered.sum() ** 2 / (eig_uncentered ** 2).sum()
    est = skdim.id.lPCA(ver="participation_ratio", center=False).fit(X)
    assert np.isclose(est.dimension_, pr_uncentered_expected)

    # the stored eigenvalues match those of X.T @ X (up to ordering)
    assert np.allclose(np.sort(est.explained_var_)[::-1], np.sort(eig_uncentered)[::-1])

    # the two options are genuinely different on this data
    assert not np.isclose(pr_centered, est.dimension_)


def test_corrint_results(data):
    #     assert np.isclose(skdim.id.CorrInt().fit(data).dimension_,np.array(ider.corint(data,k1=10,k2=20)))
    assert np.isclose(skdim.id.CorrInt().fit(data).dimension_, 2.9309171335492548)


def test_danco_results():
    x = np.zeros(9)
    for i in range(2, 11):
        print(i, end="\r")
        X = skdim.datasets.hyperBall(n=100, d=i, radius=1, random_state=0)
        x[i - 2] = skdim.id.DANCo(D=11, fractal=False, random_state=0).fit(X).dimension_

    assert np.all(x == np.array([2, 3, 4, 5, 6, 7, 8, 9, 10]))


# def test_knn_results(data):
#    x = skdim.id.KNN().fit(data)
#    x = skdim.id.KNN(k=5).fit(data)
#    x = skdim.id.KNN(ps=np.arange(30,32)).fit(data)
#    x = skdim.id.KNN(M=2).fit(data)
#    x = skdim.id.KNN(gamma=3).fit(data)


def test_knn_subsamples_without_replacement():
    # each subsample holds distinct points, as in the R package: a point
    # drawn twice adds zero-length edges to the kNN graph and biases the
    # estimate down
    X = np.zeros((400, 6))
    X[:, :3] = skdim.datasets.hyperBall(n=400, d=3, radius=1, random_state=0)
    ps = np.arange(100, 401, 100)
    for seed in range(5):
        knn = skdim.id.KNN(k=3, ps=ps, M=3, random_state=seed).fit(X)
        assert knn.dimension_ == 3


def test_mada_results(data):
    #     assert np.allclose(skdim.id.Mada(local=True,k=20).fit(data).dimension_,np.array(ider.mada(data,local=True,k=20)))
    #
    assert np.allclose(
        skdim.id.MADA().fit(data).dimension_pw_,
        np.array(
            [
                2.73873109,
                2.1619804,
                2.29577097,
                3.13300883,
                2.68340134,
                2.7744833,
                2.16936429,
                2.63976628,
                3.73803225,
                2.68782875,
                3.3468158,
                3.3375878,
                2.58747076,
                3.49101585,
                2.84130906,
                3.68365681,
                3.5694458,
                3.50015857,
                2.78155042,
                4.47995493,
                4.0897491,
                3.79781342,
                2.62101409,
                3.03665971,
                2.84263582,
                3.82414291,
                2.65283788,
                3.46869821,
                3.851816,
                3.13222988,
            ]
        ),
    )


def test_mada_does_not_modify_distance_matrix(data):
    # MADA fills the zero diagonal with the largest distance; it must do so on
    # a copy, since the caller may reuse D (CorrInt(DM=True) expects zeros)
    D = np.linalg.norm(data[:, None] - data[None, :], axis=-1)
    D_orig = D.copy()
    mada = skdim.id.MADA(DM=True).fit(D)
    np.testing.assert_array_equal(D, D_orig)
    assert np.allclose(mada.dimension_pw_, skdim.id.MADA().fit(data).dimension_pw_)


@pytest.mark.parametrize(
    "estimator, fit",
    [(skdim.id.MLE, "fit"), (skdim.id.MOM, "fit"), (skdim.id.lPCA, "fit_pw")],
)
def test_refit_without_smooth_drops_smooth_estimates(data, estimator, fit):
    # a refit with smooth=False must not leave the previous fit's smoothed
    # estimates behind for transform_pw to return
    est = estimator()
    getattr(est, fit)(data, smooth=True, n_neighbors=10)
    getattr(est, fit)(data, smooth=False, n_neighbors=10)
    assert not hasattr(est, "dimension_pw_smooth_")
    assert isinstance(est.transform_pw(), np.ndarray)


def test_mle_results(data):
    #     assert np.allclose(
    #         (skdim.id.MLE().fit(data).dimension_,
    #         skdim.id.MLE(k=5).fit(data).dimension_,
    #         skdim.id.MLE(n = 20, sigma=.1, dnoise='dnoiseGaussH').fit(data).dimension_,
    #         skdim.id.MLE(unbiased=True).fit(data).dimension_,
    #         skdim.id.MLE(K=10, neighborhood_based=False).fit(data).dimension_,
    #         skdim.id.MLE(neighborhood_aggregation='mean').fit(data).dimension_,
    #         ),
    #         (intdimr.maxLikGlobalDimEst(data,k=20)[0][0],
    #         intdimr.maxLikGlobalDimEst(data,k=5)[0][0],
    #         intdimr.maxLikGlobalDimEst(data,k=20,n = 20, sigma=.1, dnoise='dnoiseGaussH')[0][0],
    #         intdimr.maxLikGlobalDimEst(data,k=20,unbiased=True)[0][0],
    #         intdimr.maxLikGlobalDimEst(data,k=20,K=10, neighborhood_based=False)[0][0],
    #         intdimr.maxLikGlobalDimEst(data,k=20,neighborhood_aggregation='mean')[0][0]
    #         )
    #     )
    assert np.allclose(
        (
            skdim.id.MLE().fit(data).dimension_,
            skdim.id.MLE().fit(data, n_neighbors=5).dimension_,
            skdim.id.MLE(n=20, sigma=0.1, dnoise="dnoiseGaussH").fit(data).dimension_,
            skdim.id.MLE(unbiased=True).fit(data).dimension_,
            skdim.id.MLE(K=10, neighborhood_based=False).fit(data).dimension_,
            skdim.id.MLE().fit(data, comb="mean").dimension_,
        ),
        (
            3.341161830518472,
            4.350132038093711,
            3.2755228756927455,
            3.1653112078596046,
            5.312292926569348,
            3.4389424541367437,
        ),
    )


@pytest.mark.parametrize("approx", ["Haro", "guaranteed.convergence"])
def test_mle_global_dnoise(data, approx):
    # as in R maxLikGlobalDimEst: the distance-based estimate uses
    # sqrt(2)*sigma, and 'guaranteed.convergence' multiplies the noise
    # density by r
    from scipy.integrate import quad
    from scipy.stats import norm
    from sklearn.neighbors import NearestNeighbors

    est = skdim.id.MLE(
        sigma=0.1,
        dnoise="dnoiseGaussH",
        integral_approximation=approx,
        neighborhood_based=False,
    ).fit(data, n_neighbors=10)
    assert est.get_params()["dnoise"] == "dnoiseGaussH"

    dists, _ = NearestNeighbors(n_neighbors=5).fit(data).kneighbors()
    Rs = np.unique(dists)[:10]
    sigma = np.sqrt(2) * 0.1
    Rk, Rpr = Rs[-1], Rs[-1] + 100 * sigma
    tol = {"epsrel": 1e-2, "epsabs": 1e-2}
    total = 0
    for Rj in Rs[:-1]:

        def f(r, Rj=Rj):
            w = 1 if approx == "Haro" else r
            return w * norm.pdf(Rj, loc=r, scale=sigma)

        num = quad(lambda r: f(r) * np.log(Rk / r), 0, Rpr, **tol)
        den = quad(f, 0, Rpr, **tol)
        total += num[0] / den[0]
    assert est.dimension_ == pytest.approx((len(Rs) - 1) / total, rel=1e-6)


def test_tle_results(data):
    #     assert np.allclose(np.round(skdim.id.TLE().fit(data).dimension_,4),radovanovic_estimators_matlab(data,k=20)['id_tle'])
    assert np.allclose(
        np.round(skdim.id.TLE().fit(data).dimension_pw_, 4),
        np.array(
            [
                3.1975,
                3.0745,
                3.0447,
                3.3422,
                2.9231,
                3.7637,
                2.9517,
                3.2285,
                3.8731,
                2.9633,
                3.2595,
                4.1404,
                3.1353,
                3.671,
                3.6847,
                3.9358,
                3.9902,
                3.7741,
                3.5728,
                4.2938,
                4.2238,
                3.9431,
                3.0891,
                3.4052,
                4.0238,
                4.7747,
                3.9094,
                4.9064,
                4.0431,
                3.4192,
            ]
        ),
    )


def test_twonn_results(data):
    # to trigger the "n_features>25 condition"
    test_high_dim = np.zeros((len(data), 30))
    test_high_dim[:, : data.shape[1]] = data
    assert all(
        (
            np.round(skdim.id.TwoNN().fit(test_high_dim).dimension_, 5) == 4.52231,
            np.round(skdim.id.TwoNN(discard_fraction=0.05).fit(data).dimension_, 5)
            == 4.63403,
        )
    )

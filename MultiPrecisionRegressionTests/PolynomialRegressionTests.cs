using MultiPrecisionAlgebra;
using MultiPrecisionRegression;
using Precision = MultiPrecision.Pow2.N8;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N8>;

namespace MultiPrecisionRegressionTests {
    [TestClass]
    public class PolynomialRegressionTests {
        private static readonly Real tolerance = "1e-68";

        [TestMethod]
        public void QuadraticFitReturnsCoefficientsInTotalDegreeOrder() {
            Vector<Precision> u = new(-1, -1, -1, 0, 0, 0, 1, 1, 1);
            Vector<Precision> v = new(-1, 0, 1, -1, 0, 1, -1, 0, 1);
            Vector<Precision> ys = 2 + 3 * u - 4 * v + 5 * u * u + 7 * u * v - 11 * v * v;

            PolynomialRegression<Precision> model = PolynomialRegression<Precision>.Fit([u, v], ys, maxDegree: 2, intercept: null);

            Assert.AreEqual(2, model.MaxDegree);
            Assert.IsTrue((model.Parameters - new Vector<Precision>(2, 3, -4, 5, 7, -11)).Norm < tolerance);
            CollectionAssert.AreEqual(new[] { "1", "u", "v", "u^2", "uv", "v^2" }, model.GetTermNames("u", "v"));
            Assert.IsTrue(Real.Abs(model.Predict(new Vector<Precision>(2, 3)) + 41) < tolerance);

            Matrix<Precision> observations = new double[,] { { 2, 3 }, { -2, 1 } };
            Vector<Precision> predictions = model.Predict(observations);
            Assert.IsTrue((predictions - new Vector<Precision>(-41, -13)).Norm < tolerance);
            Assert.AreEqual(predictions[0], model.Predict(new Vector<Precision>(2, 3)));
        }

        [TestMethod]
        public void WeightedCubicFitIncludesMixedPowersWithAFixedIntercept() {
            Matrix<Precision> xs = new double[,] {
                { 0, 0 }, { 0, 1 }, { 0, 2 }, { 0, 3 }, { 1, 0 },
                { 1, 1 }, { 1, 2 }, { 2, 0 }, { 2, 1 }, { 3, 0 },
            };
            Vector<Precision> u = xs[.., 0], v = xs[.., 1];
            Vector<Precision> ys = 3 + 4 * u * u * v - 5 * u * v * v;
            Vector<Precision> weights = Vector<Precision>.Fill(xs.Rows, 1);
            ys[0] = 1000;
            weights[0] = 0;

            PolynomialRegression<Precision> model = PolynomialRegression<Precision>.Fit(xs, ys, maxDegree: 3, intercept: 3, weights: weights);

            Assert.IsTrue((model.Parameters - new Vector<Precision>(3, 0, 0, 0, 0, 0, 0, 4, -5, 0)).Norm < tolerance);
            CollectionAssert.AreEqual(
                new[] { "1", "u", "v", "u^2", "uv", "v^2", "u^3", "u^2v", "uv^2", "v^3" }, model.GetTermNames("u", "v"));
            Assert.IsTrue(Real.Abs(model.Predict(new Vector<Precision>(-2, 3)) - 141) < tolerance);
        }

        [TestMethod]
        public void DegreeZeroEstimatesOrPreservesTheConstantTerm() {
            Matrix<Precision> xs = new double[,] { { -1, 0 }, { 0, 1 }, { 1, -1 } };
            Vector<Precision> ys = new(1, 4, 500);
            Vector<Precision> weights = new(1, 2, 0);
            Vector<Precision> point = new(10, -3);

            PolynomialRegression<Precision> estimated = PolynomialRegression<Precision>.Fit(xs, ys, maxDegree: 0, weights: weights);
            PolynomialRegression<Precision> fixedModel = PolynomialRegression<Precision>.Fit(xs, ys, maxDegree: 0, intercept: -4);

            Assert.AreEqual(1, estimated.Parameters.Dim);
            CollectionAssert.AreEqual(new[] { "1" }, estimated.GetTermNames("u", "v"));
            Assert.IsTrue(Real.Abs(estimated.Predict(point) - 3) < tolerance);
            Assert.AreEqual(1, fixedModel.Parameters.Dim);
            Assert.AreEqual((Real)(-4), fixedModel.Predict(point));
        }

        [TestMethod]
        public void FitUsesOnlyTheSpecifiedMonomialsInListOrder() {
            Vector<Precision> u = new(0, 0, 1, 1, 2);
            Vector<Precision> v = new(0, 1, 1, 2, 1);
            Vector<Precision> ys = 2 + 3 * v - 5 * u * u * v * v * v;

            PolynomialRegression<Precision> model = PolynomialRegression<Precision>.Fit([u, v], ys,
                degrees: [[0, 0], [0, 1], [2, 3]]);
            Assert.AreEqual(5, model.MaxDegree);
            CollectionAssert.AreEqual(new[] { "1", "v", "u^2v^3" }, model.GetTermNames("u", "v"));
            Assert.IsTrue((model.Parameters - new Vector<Precision>(2, 3, -5)).Norm < tolerance);
            Assert.IsTrue(Real.Abs(model.Predict(new Vector<Precision>(2, 2)) + 152) < tolerance);
            Assert.IsTrue(Real.Abs(model.Predict(new Vector<Precision>(-2, -2)) - 156) < tolerance);

            int[][] reorderedDegrees = [[2, 3], [0, 0], [0, 1]];
            PolynomialRegression<Precision> reordered = PolynomialRegression<Precision>.Fit(Matrix<Precision>.HConcat(u, v), ys, reorderedDegrees);
            CollectionAssert.AreEqual(new[] { "u^2v^3", "1", "v" }, reordered.GetTermNames("u", "v"));
            Assert.IsTrue((reordered.Parameters - new Vector<Precision>(-5, 2, 3)).Norm < tolerance);
        }

        [TestMethod]
        public void FitWithNoConstantRowUsesZeroIntercept() {
            Vector<Precision> u = new(0, 1, -1, 1, 2);
            Vector<Precision> v = new(0, 0, 1, 2, -1);
            Vector<Precision> ys = 3 * u * u - 2 * u * v;

            PolynomialRegression<Precision> model = PolynomialRegression<Precision>.Fit([u, v], ys, degrees: [[2, 0], [1, 1]]);

            CollectionAssert.AreEqual(new[] { "u^2", "uv" }, model.GetTermNames("u", "v"));
            Assert.IsTrue((model.Parameters - new Vector<Precision>(3, -2)).Norm < tolerance);
            Assert.AreEqual(Real.Zero, model.Predict(new Vector<Precision>(0, 0)));
            Assert.IsTrue(Real.Abs(model.Predict(new Vector<Precision>(2, 1)) - 8) < tolerance);
        }

        [TestMethod]
        public void FitRejectsInvalidDegreeRows() {
            Vector<Precision> u = new(0, 1, 0);
            Vector<Precision> v = new(0, 0, 1);
            Vector<Precision> ys = u + v;

            Assert.AreEqual("degrees", Assert.ThrowsExactly<ArgumentException>(
                () => PolynomialRegression<Precision>.Fit([u, v], ys, degrees: [[1]])).ParamName);
            Assert.AreEqual("degrees", Assert.ThrowsExactly<ArgumentException>(
                () => PolynomialRegression<Precision>.Fit([u, v], ys, degrees: [null!])).ParamName);
            Assert.AreEqual("degrees", Assert.ThrowsExactly<ArgumentException>(
                () => PolynomialRegression<Precision>.Fit([u, v], ys, degrees: [[1, -1]])).ParamName);
            Assert.AreEqual("degrees", Assert.ThrowsExactly<ArgumentException>(
                () => PolynomialRegression<Precision>.Fit([u, v], ys, degrees: [[1, 1], [1, 1]])).ParamName);
            Assert.AreEqual("degrees", Assert.ThrowsExactly<ArgumentException>(
                () => PolynomialRegression<Precision>.Fit([u, v], ys, degrees: [[int.MaxValue, 1]])).ParamName);
            Assert.AreEqual("degrees", Assert.ThrowsExactly<ArgumentException>(
                () => PolynomialRegression<Precision>.Fit([u, v], ys, degrees: [[0, 0], [1, 0], [0, 1], [1, 1]])).ParamName);
            Assert.AreEqual("intercept", Assert.ThrowsExactly<ArgumentException>(
                () => PolynomialRegression<Precision>.Fit([u, v], ys, degrees: [[1, 0]], intercept: 1)).ParamName);
        }

        [TestMethod]
        public void ParallelFitsWithDifferentDegreesAndWeightsShareTheSumTable() {
            (Vector<Precision> u, Vector<Precision> v) = Vector<Precision>.MeshGrid(
                new Vector<Precision>(-1, 0, 1), new Vector<Precision>(-1, 0, 1));
            Vector<Precision> ys = 4 + 2 * u - v + u * v / 2 + v * v;
            Vector<Precision> firstWeights = new(1, 2, 1, 0, 1, 1, 3, 1, 1);
            Vector<Precision> secondWeights = new(0, 1, 2, 3, 4, 1, 2, 1, 0);
            SumTable<Precision> table = new([u, v], ys) { W = firstWeights };
            Vector<Precision> linear = PolynomialRegression<Precision>.Fit([u, v], ys, maxDegree: 1, weights: firstWeights).Parameters;
            Vector<Precision> quadratic = PolynomialRegression<Precision>.Fit([u, v], ys, maxDegree: 2, intercept: 2, weights: secondWeights).Parameters;
            Assert.AreEqual(3, linear.Dim);
            Assert.AreEqual(6, quadratic.Dim);
            Assert.IsTrue(Vector<Precision>.IsFinite(linear));
            Assert.IsTrue(Vector<Precision>.IsFinite(quadratic));

            Parallel.For(0, 32, i => {
                if (i % 2 == 0) {
                    PolynomialRegression<Precision> fit = new(table, maxDegree: 1);
                    Assert.AreEqual(linear, fit.Parameters);
                }
                else {
                    PolynomialRegression<Precision> fit = PolynomialRegression<Precision>.Fit(table, maxDegree: 2, intercept: 2, weights: secondWeights);
                    Assert.AreEqual(quadratic, fit.Parameters);
                }
            });

            Assert.AreEqual(firstWeights, table.W);
        }

        [TestMethod]
        public void SumTableFitsAnExponentWhoseSquareRequiresALargerIndex() {
            Vector<Precision> u = new(-1, 0, 1, 1);
            Vector<Precision> v = new(0, 1, 0, 2);
            SumTable<Precision> table = new([u, v], 2 * u + 3 * v);

            PolynomialRegression<Precision> fit = new(table, degrees: [[int.MaxValue, 0], [0, 1]]);

            Assert.IsTrue((fit.Parameters - new Vector<Precision>(2, 3)).Norm < tolerance);
            Assert.IsTrue(Real.Abs(fit.Predict(new Vector<Precision>(-1, 2)) - 4) < tolerance);
        }

        [TestMethod]
        public void WeightedDesignFallbackFitsWhenCachedMomentsOverflow() {
            Real scale = Real.Ldexp(Real.One, 1_100_000_000);
            Real inverseScale = Real.Ldexp(Real.One, -1_100_000_000);
            Vector<Precision> u = new(scale, 2 * scale, 0, 0);
            Vector<Precision> v = new(0, 0, scale, 2 * scale);
            Vector<Precision> ys = new(2, 4, -3, -6);
            Vector<Precision> weights = Vector<Precision>.Fill(ys.Dim, inverseScale);

            PolynomialRegression<Precision> fit = PolynomialRegression<Precision>.Fit([u, v], ys,
                maxDegree: 1, intercept: 0, weights: weights);

            Assert.AreEqual(Real.Zero, fit.Parameters[0]);
            Assert.IsTrue((fit.Parameters[1..] * scale - new Vector<Precision>(2, -3)).Norm < tolerance);
        }

        [TestMethod]
        public void TermNamesAndPredictionsValidateFeatureInputs() {
            Matrix<Precision> xs = new double[,] { { 0, 0 }, { 1, 0 }, { 0, 1 } };
            PolynomialRegression<Precision> model = PolynomialRegression<Precision>.Fit(xs, new Vector<Precision>(1, 2, 3), maxDegree: 1);

            Assert.ThrowsExactly<ArgumentException>(() => model.GetTermNames("u"));
            Assert.ThrowsExactly<ArgumentException>(() => model.GetTermNames("u", "v", "w"));
            Assert.ThrowsExactly<ArgumentException>(() => model.GetTermNames("u", " "));
            Assert.AreEqual("xs", Assert.ThrowsExactly<ArgumentException>(() => model.Predict(new Vector<Precision>(1, 2, 3))).ParamName);
            Assert.AreEqual("xs", Assert.ThrowsExactly<ArgumentException>(() => model.Predict(Matrix<Precision>.Zero(1, 3))).ParamName);
        }

        [TestMethod]
        public void FitRejectsNegativeAndUnderdeterminedDegrees() {
            Matrix<Precision> xs = new double[,] { { 0, 0 }, { 1, 0 }, { 0, 1 } };
            Vector<Precision> ys = new(1, 2, 3);

            Assert.AreEqual("maxDegree", Assert.ThrowsExactly<ArgumentOutOfRangeException>(
                () => PolynomialRegression<Precision>.Fit(xs, ys, maxDegree: -1)).ParamName);
            Assert.AreEqual("maxDegree", Assert.ThrowsExactly<ArgumentException>(
                () => PolynomialRegression<Precision>.Fit(xs, ys, maxDegree: int.MaxValue)).ParamName);
        }
    }
}

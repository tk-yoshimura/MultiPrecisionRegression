using MultiPrecisionAlgebra;
using MultiPrecisionRegression;
using Precision = MultiPrecision.Pow2.N8;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N8>;

namespace MultiPrecisionRegressionTests {
    [TestClass]
    public class MultipleLinearRegressionTests {
        private static readonly Real tolerance = "1e-68";

        [TestMethod]
        [DataRow(0)]
        [DataRow(2)]
        public void FitUsesObservationWeightsAndPreservesFixedIntercept(int intercept) {
            Matrix<Precision> xs = new double[,] { { 1, 0 }, { 1, 0 }, { 0, 1 }, { 1, 1 } };
            Vector<Precision> ys = new(intercept + 3, intercept + 7, intercept - 2, 100);
            Vector<Precision> weights = new(3, 1, 2, 0);

            MultipleLinearRegression<Precision> model = MultipleLinearRegression<Precision>.Fit(xs, ys, intercept, weights);
            Vector<Precision> parameters = model.Parameters;
            Vector<Precision> expected = new(intercept, 4, -2);

            Assert.AreEqual((Real)intercept, parameters[0]);
            Assert.IsTrue((parameters - expected).Norm < tolerance);
        }

        [TestMethod]
        public void WeightedColumnAndMatrixFitsEstimateTheSameIntercept() {
            Vector<Precision> u = new(0, 1, 0, 1, 2);
            Vector<Precision> v = new(0, 0, 1, 1, 3);
            Vector<Precision> ys = 5 + 2 * u - 3 * v;
            Vector<Precision> weights = new(0.5, 2, 0.25, 3, 0);
            ys[4] = 1000;

            var columns = MultipleLinearRegression<Precision>.Fit([u, v], ys, weights: weights);
            var matrix = MultipleLinearRegression<Precision>.Fit(Matrix<Precision>.HConcat(u, v), ys, weights: weights);

            Assert.AreEqual(matrix.Parameters, columns.Parameters);
            Assert.IsTrue((columns.Parameters - new Vector<Precision>(5, 2, -3)).Norm < tolerance);
        }

        [TestMethod]
        public void ModelPredictsNewObservations() {
            Vector<Precision> x1 = new(0, 1, 0, 1);
            Vector<Precision> x2 = new(0, 0, 1, 1);
            Vector<Precision> ys = new(5, 7, 2, 4);
            MultipleLinearRegression<Precision> model = MultipleLinearRegression<Precision>.Fit([x1, x2], ys);
            Matrix<Precision> newObservations = new double[,] { { 3, 2 }, { 2, 3 } };

            Vector<Precision> parameters = model.Parameters;
            parameters[0] = 0;

            Assert.IsTrue(Real.Abs(model.Predict(new Vector<Precision>(3, 2)) - 5) < tolerance);
            Assert.IsTrue((model.Predict(newObservations) - new Vector<Precision>(5, 0)).Norm < tolerance);
        }

        [TestMethod]
        public void FitRejectsInconsistentObservationCounts() {
            Vector<Precision> u = new(0, 1, 0);
            Vector<Precision> v = new(0, 0, 1);
            Vector<Precision> shortVector = new(0, 1);
            Matrix<Precision> matrix = Matrix<Precision>.HConcat(u, v);

            Assert.AreEqual("xs", Assert.ThrowsExactly<ArgumentException>(
                () => MultipleLinearRegression<Precision>.Fit([], u)).ParamName);
            Assert.AreEqual("xs", Assert.ThrowsExactly<ArgumentException>(
                () => MultipleLinearRegression<Precision>.Fit([u, shortVector], u)).ParamName);
            Assert.AreEqual("xs", Assert.ThrowsExactly<ArgumentException>(
                () => MultipleLinearRegression<Precision>.Fit([u, null!], u)).ParamName);
            Assert.AreEqual("ys", Assert.ThrowsExactly<ArgumentException>(
                () => MultipleLinearRegression<Precision>.Fit([u, v], shortVector)).ParamName);
            Assert.AreEqual("ys", Assert.ThrowsExactly<ArgumentException>(
                () => MultipleLinearRegression<Precision>.Fit(matrix, shortVector)).ParamName);
        }

        [TestMethod]
        public void PredictRejectsTheWrongNumberOfFeatures() {
            Matrix<Precision> xs = new double[,] { { 0, 0 }, { 1, 0 }, { 0, 1 } };
            MultipleLinearRegression<Precision> model = MultipleLinearRegression<Precision>.Fit(xs, new Vector<Precision>(1, 2, 3));

            Assert.AreEqual("xs", Assert.ThrowsExactly<ArgumentException>(
                () => model.Predict(new Vector<Precision>(1, 2, 3))).ParamName);
            Assert.ThrowsExactly<ArgumentException>(() => model.Predict(Matrix<Precision>.Zero(1, 3)));
        }
    }
}

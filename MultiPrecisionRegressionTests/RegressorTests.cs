using MultiPrecisionAlgebra;
using MultiPrecisionRegression;
using Precision = MultiPrecision.Pow2.N8;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N8>;

namespace MultiPrecisionRegressionTests {
    [TestClass]
    public class RegressorTests {
        private static readonly Real tolerance = "1e-68";

        [TestMethod]
        public void FitEstimatesInterceptAndCoefficientsAtFullPrecision() {
            Vector<Precision> x1 = new(0, 1, 0, 2);
            Vector<Precision> x2 = new(0, 0, 1, 3);
            Real slope = "1.125000000000000000000000000000000000000000000000000000000000001";
            Vector<Precision> ys = 2 + slope * x1 - 3 * x2;
            Regressor<Precision> regressor = new([x1, x2], ys);

            Vector<Precision> parameters = regressor.Fit();
            Vector<Precision> expected = new(2, slope, -3);

            Assert.AreEqual(4, regressor.N);
            Assert.AreEqual(3, regressor.Features);
            Assert.IsTrue((parameters - expected).Norm < tolerance);
            Assert.IsTrue(regressor.Error(parameters).Norm < tolerance);
            Assert.AreEqual(-ys, regressor.Error(Vector<Precision>.Zero(3)));
            Assert.AreEqual(ys.SquareNorm, regressor.Cost(Vector<Precision>.Zero(3)));
        }

        [TestMethod]
        public void RegressorRejectsMismatchedDimensions() {
            Matrix<Precision> xs = new double[,] { { 0, 0 }, { 1, 0 }, { 0, 1 } };
            Vector<Precision> ys = new(1, 2, 3);
            Vector<Precision> shortVector = new(1, 2);
            Regressor<Precision> regressor = new(xs, ys);

            Assert.AreEqual("ys", Assert.ThrowsExactly<ArgumentException>(() => new Regressor<Precision>(xs, shortVector)).ParamName);
            Assert.AreEqual("weights", Assert.ThrowsExactly<ArgumentException>(() => regressor.Fit(shortVector)).ParamName);
            Assert.AreEqual("parameters", Assert.ThrowsExactly<ArgumentException>(() => regressor.Error(shortVector)).ParamName);
        }
    }
}

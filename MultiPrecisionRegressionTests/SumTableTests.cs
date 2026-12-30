using MultiPrecisionAlgebra;
using MultiPrecisionRegression;
using Precision = MultiPrecision.Pow2.N8;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N8>;

namespace MultiPrecisionRegressionTests {
    [TestClass]
    public class SumTableTests {
        [TestMethod]
        public void SingleFeatureConstructorAcceptsTheSameMomentIndices() {
            Vector<Precision> x = new(1, 2, 3);
            Vector<Precision> ys = new(4, 5, 6);
            SumTable<Precision> table = new(x, ys);

            Assert.AreEqual(1, table.FeatureCount);
            Assert.AreEqual((Real)78, table[[2], 1]);
        }

        [TestMethod]
        public void MomentsUseExponentValuesAndKeepSnapshotsOfInputsAndWeights() {
            Vector<Precision> u = new(1, 2, 3);
            Vector<Precision> v = new(2, 3, 4);
            Vector<Precision> y = new(2, 3, 5);
            SumTable<Precision> table = new([u, v], y);
            u[2] = 0;
            v[2] = 0;
            y[2] = 0;

            int[] exponents = [2, 1];
            Real moment = table[exponents, 1];
            exponents[0] = 0;
            Assert.AreEqual((Real)220, moment);
            Assert.AreSame(moment, table[[2, 1], 1]);

            Vector<Precision> weights = new(1, 0, 2);
            table.W = weights;
            weights[2] = 0;
            Vector<Precision> returnedWeights = table.W!;
            returnedWeights[0] = 0;
            Assert.AreEqual((Real)364, table[[2, 1], 1]);
            Assert.AreEqual((Real)3, table[[0, 0], 0]);

            table.W = null;
            Assert.AreEqual(moment, table[[2, 1], 1]);
        }

        [TestMethod]
        public void MatrixMomentsCombineTwoFeaturesWithTheSquaredResponse() {
            Matrix<Precision> xs = new double[,] { { 1, 2 }, { -2, 1 }, { 3, -1 } };
            Vector<Precision> ys = new(2, 3, -1);
            SumTable<Precision> table = new(xs, ys);
            xs[1, 0] = 0;
            ys[1] = 0;

            Assert.AreEqual((Real)(-13), table[[1, 1], 2]);
            Assert.AreEqual((Real)14, table[[0, 0], 2]);

            table.W = new Vector<Precision>(0.5, 2, 0);
            Assert.AreEqual((Real)(-32), table[[1, 1], 2]);
            Assert.AreEqual((Real)20, table[[0, 0], 2]);
        }

        [TestMethod]
        public void RejectsInvalidObservationShapesAndMomentArguments() {
            Vector<Precision> ys = new(1, 2, 3);
            Matrix<Precision> xs = new double[,] { { 0, 0 }, { 1, 0 }, { 0, 1 } };
            SumTable<Precision> table = new(xs, ys);

            Matrix<Precision> empty = new Real[0, 2];
            Assert.AreEqual("xs", Assert.ThrowsExactly<ArgumentException>(() => new SumTable<Precision>(empty, ys)).ParamName);
            Assert.AreEqual("ys", Assert.ThrowsExactly<ArgumentException>(
                () => new SumTable<Precision>(xs, new Vector<Precision>(1, 2))).ParamName);
            Assert.AreEqual("xns", Assert.ThrowsExactly<ArgumentException>(() => _ = table[[1], 0]).ParamName);
            Assert.AreEqual("xns", Assert.ThrowsExactly<ArgumentException>(() => _ = table[[1, -1], 0]).ParamName);
            Assert.AreEqual("yn", Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => _ = table[[1, 0], -1]).ParamName);
            Assert.ThrowsExactly<ArgumentException>(() => table.W = new Vector<Precision>(1, 1));
            Assert.IsNull(table.W);
        }
    }
}

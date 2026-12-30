using MultiPrecisionAlgebra;
using MultiPrecisionRegression;
using Precision = MultiPrecision.Pow2.N8;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N8>;

namespace MultiPrecisionRegressionTests {
    [TestClass]
    public class SumTableTests {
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
    }
}

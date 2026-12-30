using MultiPrecisionAlgebra;
using MultiPrecisionRegression;
using Precision = MultiPrecision.Pow2.N8;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N8>;

namespace MultiPrecisionRegressionTests {
    [TestClass]
    public class RationalRegressionTests {
        private static readonly Real tolerance = "1e-68";

        [TestMethod]
        public void FitRecoversQuadraticNumeratorAndLinearDenominator() {
            Vector<Precision> x = new(-2, -1, 0, 1, 2, 3);
            Real slope = "1.125000000000000000000000000000000000000000000000000000000000001";
            Vector<Precision> ys = (2 + slope * x + 5 * x * x) / (1 + 3 * x);

            RationalRegression<Precision> model = RationalRegression<Precision>.Fit([x], ys,
                numeratorMaxDegree: 2, denominatorMaxDegree: 1);

            Assert.AreEqual(2, model.NumeratorMaxDegree);
            Assert.AreEqual(1, model.DenominatorMaxDegree);
            Assert.IsTrue((model.NumeratorParameters - new Vector<Precision>(2, slope, 5)).Norm < tolerance);
            Assert.AreEqual(Real.One, model.DenominatorParameters[0]);
            Assert.IsTrue((model.DenominatorParameters - new Vector<Precision>(1, 3)).Norm < tolerance);
            (string[] numeratorTerms, string[] denominatorTerms) = model.GetTermNames("x");
            CollectionAssert.AreEqual(new[] { "1", "x", "x^2" }, numeratorTerms);
            CollectionAssert.AreEqual(new[] { "1", "x" }, denominatorTerms);

            Matrix<Precision> observations = new double[,] { { 4 }, { 5 } };
            Vector<Precision> expected = new((82 + 4 * slope) / 13, (127 + 5 * slope) / 16);
            Assert.IsTrue((model.Predict(observations) - expected).Norm < tolerance);
        }

        [TestMethod]
        public void WeightedFitRecoversMixedDenominatorTermsWithAFixedIntercept() {
            Vector<Precision> u = new(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
            Vector<Precision> v = new(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3);
            Vector<Precision> ys = (3 + 2 * u + v) / (1 + u - v + 2 * u * u + 3 * u * v + 4 * v * v);
            Vector<Precision> weights = Vector<Precision>.Fill(ys.Dim, 1);
            ys[5] = 1000;
            weights[5] = 0;

            Matrix<Precision> xs = Matrix<Precision>.HConcat(u, v);
            RationalRegression<Precision> model = RationalRegression<Precision>.Fit(xs, ys,
                numeratorMaxDegree: 1, denominatorMaxDegree: 2, intercept: 3, weights: weights);

            Assert.AreEqual((Real)3, model.NumeratorParameters[0]);
            Assert.IsTrue((model.NumeratorParameters - new Vector<Precision>(3, 2, 1)).Norm < tolerance);
            Assert.IsTrue((model.DenominatorParameters - new Vector<Precision>(1, 1, -1, 2, 3, 4)).Norm < tolerance);
            (string[] numeratorTerms, string[] denominatorTerms) = model.GetTermNames("u", "v");
            CollectionAssert.AreEqual(new[] { "1", "u", "v" }, numeratorTerms);
            CollectionAssert.AreEqual(new[] { "1", "u", "v", "u^2", "uv", "v^2" }, denominatorTerms);
            Assert.IsTrue(Real.Abs(model.Predict(new Vector<Precision>(4, 2)) - (Real)13 / 75) < tolerance);

            Vector<Precision> lower = new(-1, -1), upper = new(1, 1);
            Assert.IsTrue(model.VerifyDenominatorLowerBound(lower, upper, minimum: "0.25"));
            Assert.IsFalse(model.VerifyDenominatorLowerBound(lower, upper, minimum: "0.7"));
        }

        [TestMethod]
        public void DegreeZeroDenominatorGivesPolynomialRegression() {
            Vector<Precision> x = new(-1, 0, 1, 2);
            Vector<Precision> ys = 2 + x * x;

            RationalRegression<Precision> rational = RationalRegression<Precision>.Fit([x], ys,
                numeratorMaxDegree: 2, denominatorMaxDegree: 0);
            PolynomialRegression<Precision> polynomial = PolynomialRegression<Precision>.Fit([x], ys, maxDegree: 2);

            Assert.AreEqual(1, rational.DenominatorParameters.Dim);
            Assert.AreEqual(Real.One, rational.DenominatorParameters[0]);
            Assert.AreEqual(polynomial.Parameters, rational.NumeratorParameters);

            Vector<Precision> lower = new((Real)(-1)), upper = new((Real)2);
            Assert.IsTrue(rational.VerifyDenominatorLowerBound(lower, upper, minimum: 1));
            Assert.IsFalse(rational.VerifyDenominatorLowerBound(lower, upper, minimum: 2));
        }

        [TestMethod]
        public void DegreeZeroNumeratorGivesConstantOverPolynomial() {
            Vector<Precision> x = new(0, 1, 2, 3);
            Vector<Precision> ys = Vector<Precision>.Fill(x.Dim, 2) / (1 + x);

            RationalRegression<Precision> model = RationalRegression<Precision>.Fit([x], ys,
                numeratorMaxDegree: 0, denominatorMaxDegree: 1);

            Assert.AreEqual(1, model.NumeratorParameters.Dim);
            Assert.IsTrue(Real.Abs(model.NumeratorParameters[0] - 2) < tolerance);
            Assert.IsTrue(Real.Abs(model.Predict(new Vector<Precision>((Real)4)) - (Real)2 / 5) < tolerance);
        }

        [TestMethod]
        public void DenominatorBoundIncludesEqualityAndDefaultsToZero() {
            Vector<Precision> x = new((Real)(-1)), ys = new((Real)"0.5");
            RationalRegression<Precision> model = RationalRegression<Precision>.Fit([x], ys,
                numeratorMaxDegree: 0, denominatorMaxDegree: 1, intercept: 1);
            Vector<Precision> upper = new((Real)1);

            Assert.AreEqual(new Vector<Precision>(1, -1), model.DenominatorParameters);
            Assert.IsTrue(model.VerifyDenominatorLowerBound(x, upper, samplesPerAxis: 2));
            Assert.IsTrue(model.VerifyDenominatorLowerBound(upper, upper));
            Assert.IsFalse(model.VerifyDenominatorLowerBound(x, upper, minimum: "0.125"));
        }

        [TestMethod]
        public void DenominatorBoundChecksInteriorGridPoints() {
            Vector<Precision> x = new(-1, 0, 1, 2);
            Vector<Precision> denominator = 1 - 8 * x + (Real)"15.9375" * x * x;
            Vector<Precision> ys = Vector<Precision>.Fill(x.Dim, 1) / denominator;
            RationalRegression<Precision> model = RationalRegression<Precision>.Fit([x], ys,
                numeratorMaxDegree: 0, denominatorMaxDegree: 2, intercept: 1);
            Vector<Precision> lower = new((Real)0), upper = new((Real)1);

            Assert.IsTrue(model.VerifyDenominatorLowerBound(lower, upper, samplesPerAxis: 2));
            Assert.IsFalse(model.VerifyDenominatorLowerBound(lower, upper));
            Assert.ThrowsExactly<ArgumentException>(() => model.VerifyDenominatorLowerBound(upper, lower));
        }

        [TestMethod]
        public void FitUsesIndependentDegreeListsAndKeepsDenominatorNormalization() {
            Vector<Precision> u = new(0, 1, 2, 0, 1, 2);
            Vector<Precision> v = new(1, 1, 1, 2, 2, 2);
            Vector<Precision> ys = (2 * v + u * u * v * v * v) / (1 + 2 * u);
            RationalRegression<Precision> model = RationalRegression<Precision>.Fit([u, v], ys,
                numeratorDegrees: [[0, 1], [2, 3]], denominatorDegrees: [[1, 0]]);

            Assert.AreEqual(5, model.NumeratorMaxDegree);
            Assert.AreEqual(1, model.DenominatorMaxDegree);
            (string[] numerator, string[] denominator) = model.GetTermNames("u", "v");
            CollectionAssert.AreEqual(new[] { "v", "u^2v^3" }, numerator);
            CollectionAssert.AreEqual(new[] { "1", "u" }, denominator);
            Assert.IsTrue((model.NumeratorParameters - new Vector<Precision>(2, 1)).Norm < tolerance);
            Assert.IsTrue((model.DenominatorParameters - new Vector<Precision>(1, 2)).Norm < tolerance);
            Assert.IsTrue(Real.Abs(model.Predict(new Vector<Precision>(3, 2)) - (Real)76 / 7) < tolerance);

            Vector<Precision> lower = new(0, 1), upper = new(2, 2);
            Assert.IsTrue(model.VerifyDenominatorLowerBound(lower, upper, minimum: 1));
            Assert.IsFalse(model.VerifyDenominatorLowerBound(lower, upper, minimum: 2));
        }

        [TestMethod]
        public void SumTableSupportsTotalDegreesAndIndependentDegreeLists() {
            Vector<Precision> x = new(0, 1, 2, 3, 4, 5);
            Vector<Precision> ys = (2 + 3 * x + 5 * x * x) / (1 + 2 * x);
            Vector<Precision> weights = new(1, 2, 1, 3, 1, 0);
            ys[5] = 1000;
            SumTable<Precision> table = new(x, ys) { W = weights };

            RationalRegression<Precision> total = new(table, numeratorMaxDegree: 2, denominatorMaxDegree: 1, intercept: 2);
            RationalRegression<Precision> specified = RationalRegression<Precision>.Fit(table,
                numeratorDegrees: [[2], [0], [1]], denominatorDegrees: [[1]]);
            RationalRegression<Precision> directTotal = RationalRegression<Precision>.Fit([x], ys,
                numeratorMaxDegree: 2, denominatorMaxDegree: 1, intercept: 2, weights: weights);
            RationalRegression<Precision> directSpecified = RationalRegression<Precision>.Fit(Matrix<Precision>.HConcat(x), ys,
                numeratorDegrees: [[2], [0], [1]], denominatorDegrees: [[1]], weights: weights);

            Assert.IsTrue((total.NumeratorParameters - new Vector<Precision>(2, 3, 5)).Norm < tolerance);
            Assert.IsTrue((specified.NumeratorParameters - new Vector<Precision>(5, 2, 3)).Norm < tolerance);
            Assert.IsTrue((total.DenominatorParameters - new Vector<Precision>(1, 2)).Norm < tolerance);
            Assert.IsTrue((specified.DenominatorParameters - total.DenominatorParameters).Norm < tolerance);
            Assert.AreEqual(total.NumeratorParameters, directTotal.NumeratorParameters);
            Assert.AreEqual(total.DenominatorParameters, directTotal.DenominatorParameters);
            Assert.AreEqual(specified.NumeratorParameters, directSpecified.NumeratorParameters);
            Assert.AreEqual(specified.DenominatorParameters, directSpecified.DenominatorParameters);
        }

        [TestMethod]
        public void SumTableFitsFiniteDesignColumnsWhenSeparateMomentsOverflow() {
            Real scale = Real.Ldexp(Real.One, 1_100_000_000);
            Real intercept = Real.Ldexp(Real.One, -1_100_000_000);
            Vector<Precision> x = new(scale, 2 * scale, 3 * scale);
            Vector<Precision> ys = new(intercept / 2, intercept / 3, intercept / 4);

            RationalRegression<Precision> fit = new(new SumTable<Precision>(x, ys),
                numeratorMaxDegree: 0, denominatorMaxDegree: 1, intercept: intercept);

            Assert.IsTrue(Real.Abs(fit.DenominatorParameters[1] * scale - 1) < tolerance);
        }

        [TestMethod]
        public void SharedPowersUseTheCorrectFeatureAndCurrentObservations() {
            (Vector<Precision> u, Vector<Precision> v) = Vector<Precision>.MeshGrid(
                new Vector<Precision>(-2, -1, 0, 1, 2), new Vector<Precision>(-1, 0, 1, 2));
            Vector<Precision> u5 = u * u * u * u * u, v5 = v * v * v * v * v;
            Vector<Precision> ys = (1 + 2 * u * v5 - 3 * u * u * v5 + 4 * u5) / (1 + v5 / 4);

            RationalRegression<Precision> model = RationalRegression<Precision>.Fit([u, v], ys,
                numeratorDegrees: [[0, 0], [1, 5], [2, 5], [5, 0]], denominatorDegrees: [[0, 5]]);

            Assert.IsTrue((model.NumeratorParameters - new Vector<Precision>(1, 2, -3, 4)).Norm < tolerance);
            Assert.IsTrue((model.DenominatorParameters - new Vector<Precision>(1, 0.25)).Norm < tolerance);

            Matrix<Precision> observations = new double[,] { { 2, -1 } };
            Assert.IsTrue(Real.Abs(model.Predict(observations)[0] - (Real)548 / 3) < tolerance);

            observations[0, 0] = 1;
            observations[0, 1] = 2;
            Assert.IsTrue(Real.Abs(model.Predict(observations)[0] + 3) < tolerance);
        }

        [TestMethod]
        [DataRow(1)]
        [DataRow(2)]
        public void FitRejectsAnExplicitDenominatorConstant(int featureCount) {
            Matrix<Precision> xs = Matrix<Precision>.Fill(3, featureCount, 1);
            Vector<Precision> ys = new(1, 2, 3);
            int[] constant = new int[featureCount];
            int[] linear = new int[featureCount];
            linear[0] = 1;

            Assert.AreEqual("denominatorDegrees", Assert.ThrowsExactly<ArgumentException>(
                () => RationalRegression<Precision>.Fit(xs, ys,
                    numeratorDegrees: [constant], denominatorDegrees: [linear, constant])).ParamName);
        }

        [TestMethod]
        public void FitRejectsNegativeDegreesAndTooManyCombinedCoefficients() {
            Vector<Precision> x = new(0, 1, 2);
            Vector<Precision> ys = new(1, 2, 3);

            Assert.AreEqual("numeratorMaxDegree", Assert.ThrowsExactly<ArgumentOutOfRangeException>(
                () => RationalRegression<Precision>.Fit([x], ys, numeratorMaxDegree: -1, denominatorMaxDegree: 1)).ParamName);
            Assert.AreEqual("denominatorMaxDegree", Assert.ThrowsExactly<ArgumentOutOfRangeException>(
                () => RationalRegression<Precision>.Fit([x], ys, numeratorMaxDegree: 1, denominatorMaxDegree: -1)).ParamName);
            Assert.AreEqual("denominatorMaxDegree", Assert.ThrowsExactly<ArgumentException>(
                () => RationalRegression<Precision>.Fit([x], ys, numeratorMaxDegree: 1, denominatorMaxDegree: 2)).ParamName);
        }
    }
}

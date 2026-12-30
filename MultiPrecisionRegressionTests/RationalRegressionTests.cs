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
            (Vector<Precision> u, Vector<Precision> v) = Vector<Precision>.MeshGrid(
                new Vector<Precision>(0, 1, 2, 3), new Vector<Precision>(0, 1, 2, 3));
            Real slope = "1.125000000000000000000000000000000000000000000000000000000000001";
            Vector<Precision> ys = (2 + slope * u - 2 * v + 5 * u * u + 7 * u * v + 3 * v * v) / (1 + 3 * u + 2 * v);

            RationalRegression<Precision> model = RationalRegression<Precision>.Fit([u, v], ys,
                numeratorMaxDegree: 2, denominatorMaxDegree: 1);

            Assert.AreEqual(2, model.NumeratorMaxDegree);
            Assert.AreEqual(1, model.DenominatorMaxDegree);
            Assert.IsTrue((model.NumeratorParameters - new Vector<Precision>(2, slope, -2, 5, 7, 3)).Norm < tolerance);
            Assert.AreEqual(Real.One, model.DenominatorParameters[0]);
            Assert.IsTrue((model.DenominatorParameters - new Vector<Precision>(1, 3, 2)).Norm < tolerance);
            (string[] numeratorTerms, string[] denominatorTerms) = model.GetTermNames("u", "v");
            CollectionAssert.AreEqual(new[] { "1", "u", "v", "u^2", "uv", "v^2" }, numeratorTerms);
            CollectionAssert.AreEqual(new[] { "1", "u", "v" }, denominatorTerms);

            Matrix<Precision> observations = new double[,] { { 4, 2 }, { 5, 1 } };
            Vector<Precision> expected = new((146 + 4 * slope) / 17, (163 + 5 * slope) / 18);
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
            (Vector<Precision> u, Vector<Precision> v) = Vector<Precision>.MeshGrid(
                new Vector<Precision>(-1, 0, 1), new Vector<Precision>(-1, 0, 1));
            Vector<Precision> ys = 2 + u * u - u * v + 2 * v * v;

            RationalRegression<Precision> rational = RationalRegression<Precision>.Fit([u, v], ys,
                numeratorMaxDegree: 2, denominatorMaxDegree: 0);
            PolynomialRegression<Precision> polynomial = PolynomialRegression<Precision>.Fit([u, v], ys, maxDegree: 2);

            Assert.AreEqual(1, rational.DenominatorParameters.Dim);
            Assert.AreEqual(Real.One, rational.DenominatorParameters[0]);
            Assert.AreEqual(polynomial.Parameters, rational.NumeratorParameters);
            Assert.IsTrue(Real.Abs(rational.Predict(new Vector<Precision>(2, 3)) - 18) < tolerance);

            Vector<Precision> lower = new(-1, 0), upper = new(2, 3);
            Assert.IsTrue(rational.VerifyDenominatorLowerBound(lower, upper, minimum: 1));
            Assert.IsFalse(rational.VerifyDenominatorLowerBound(lower, upper, minimum: 2));
        }

        [TestMethod]
        public void DegreeZeroNumeratorGivesConstantOverPolynomial() {
            (Vector<Precision> u, Vector<Precision> v) = Vector<Precision>.MeshGrid(
                new Vector<Precision>(0, 1, 2), new Vector<Precision>(0, 1));
            Vector<Precision> ys = Vector<Precision>.Fill(u.Dim, 2) / (1 + u + 2 * v);

            RationalRegression<Precision> model = RationalRegression<Precision>.Fit([u, v], ys,
                numeratorMaxDegree: 0, denominatorMaxDegree: 1);

            Assert.AreEqual(1, model.NumeratorParameters.Dim);
            Assert.IsTrue(Real.Abs(model.NumeratorParameters[0] - 2) < tolerance);
            Assert.IsTrue((model.DenominatorParameters - new Vector<Precision>(1, 1, 2)).Norm < tolerance);
            Assert.IsTrue(Real.Abs(model.Predict(new Vector<Precision>(4, 3)) - (Real)2 / 11) < tolerance);
        }

        [TestMethod]
        public void DenominatorBoundIncludesEqualityAndDefaultsToZero() {
            Matrix<Precision> xs = new double[,] { { -1, 0 }, { 0, -1 } };
            Vector<Precision> ys = new(0.5, 0.5);
            RationalRegression<Precision> model = RationalRegression<Precision>.Fit(xs, ys,
                numeratorMaxDegree: 0, denominatorMaxDegree: 1, intercept: 1);
            Vector<Precision> lower = new(0, 0), upper = new(0.5, 0.5);

            Assert.AreEqual(new Vector<Precision>(1, -1, -1), model.DenominatorParameters);
            Assert.IsTrue(model.VerifyDenominatorLowerBound(lower, upper, samplesPerAxis: 2));
            Assert.IsTrue(model.VerifyDenominatorLowerBound(upper, upper));
            Assert.IsFalse(model.VerifyDenominatorLowerBound(lower, upper, minimum: "0.125"));
        }

        [TestMethod]
        public void DenominatorBoundChecksInteriorGridPoints() {
            (Vector<Precision> u, Vector<Precision> v) = Vector<Precision>.MeshGrid(
                new Vector<Precision>(-1, 0, 1), new Vector<Precision>(-1, 0, 1));
            Vector<Precision> centeredU = u - 0.25, centeredV = v - 0.75;
            Vector<Precision> denominator = (centeredU * centeredU + centeredV * centeredV - 0.015625) / (Real)0.609375;
            Vector<Precision> ys = Vector<Precision>.Fill(u.Dim, 1) / denominator;
            RationalRegression<Precision> model = RationalRegression<Precision>.Fit([u, v], ys,
                numeratorMaxDegree: 0, denominatorMaxDegree: 2, intercept: 1);
            Vector<Precision> lower = new(0, 0), upper = new(1, 1);

            Assert.IsTrue(model.VerifyDenominatorLowerBound(lower, upper, samplesPerAxis: 2));
            Assert.IsTrue(model.VerifyDenominatorLowerBound(new Vector<Precision>(0.25, 0), new Vector<Precision>(0.25, 1), samplesPerAxis: 2));
            Assert.IsFalse(model.VerifyDenominatorLowerBound(lower, upper));
            Assert.IsFalse(model.VerifyDenominatorLowerBound(new Vector<Precision>(0.25, 0), new Vector<Precision>(0.25, 1)));
            Assert.ThrowsExactly<ArgumentException>(() => model.VerifyDenominatorLowerBound(new Vector<Precision>(0, 2), upper));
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
            (Vector<Precision> u, Vector<Precision> v) = Vector<Precision>.MeshGrid(
                new Vector<Precision>(0, 1, 2, 3), new Vector<Precision>(0, 1, 2, 3));
            Vector<Precision> ys = (2 + 3 * u + 4 * v + 5 * u * u + 6 * u * v + 7 * v * v) / (1 + 2 * u + 3 * v);
            Vector<Precision> weights = Vector<Precision>.Fill(ys.Dim, 1);
            weights[1] = 0.5;
            weights[5] = 0;
            ys[5] = 1000;
            SumTable<Precision> table = new([u, v], ys) { W = weights };
            int[][] numeratorDegrees = [[2, 0], [0, 0], [1, 1], [1, 0], [0, 2], [0, 1]];
            int[][] denominatorDegrees = [[0, 1], [1, 0]];

            RationalRegression<Precision> total = new(table, numeratorMaxDegree: 2, denominatorMaxDegree: 1, intercept: 2);
            RationalRegression<Precision> specified = RationalRegression<Precision>.Fit(table, numeratorDegrees, denominatorDegrees);
            RationalRegression<Precision> directTotal = RationalRegression<Precision>.Fit([u, v], ys,
                numeratorMaxDegree: 2, denominatorMaxDegree: 1, intercept: 2, weights: weights);
            RationalRegression<Precision> directSpecified = RationalRegression<Precision>.Fit(Matrix<Precision>.HConcat(u, v), ys,
                numeratorDegrees, denominatorDegrees, weights: weights);

            Assert.IsTrue((total.NumeratorParameters - new Vector<Precision>(2, 3, 4, 5, 6, 7)).Norm < tolerance);
            Assert.IsTrue((specified.NumeratorParameters - new Vector<Precision>(5, 2, 6, 3, 7, 4)).Norm < tolerance);
            Assert.IsTrue((total.DenominatorParameters - new Vector<Precision>(1, 2, 3)).Norm < tolerance);
            Assert.IsTrue((specified.DenominatorParameters - new Vector<Precision>(1, 3, 2)).Norm < tolerance);
            Assert.AreEqual(total.NumeratorParameters, directTotal.NumeratorParameters);
            Assert.AreEqual(total.DenominatorParameters, directTotal.DenominatorParameters);
            Assert.AreEqual(specified.NumeratorParameters, directSpecified.NumeratorParameters);
            Assert.AreEqual(specified.DenominatorParameters, directSpecified.DenominatorParameters);
        }

        [TestMethod]
        public void SumTableFitsFiniteDesignColumnsWhenSeparateMomentsOverflow() {
            Real scale = Real.Ldexp(Real.One, 1_100_000_000);
            Real intercept = Real.Ldexp(Real.One, -1_100_000_000);
            (Vector<Precision> u, Vector<Precision> v) = Vector<Precision>.MeshGrid(
                new Vector<Precision>(0, scale, 2 * scale), new Vector<Precision>(0, scale, 2 * scale));
            Vector<Precision> ys = Vector<Precision>.Fill(u.Dim, intercept) / (1 + u / scale + 2 * (v / scale));

            RationalRegression<Precision> fit = new(new SumTable<Precision>([u, v], ys),
                numeratorMaxDegree: 0, denominatorMaxDegree: 1, intercept: intercept);

            Assert.AreEqual(intercept, fit.NumeratorParameters[0]);
            Assert.IsTrue((fit.DenominatorParameters[1..] * scale - new Vector<Precision>(1, 2)).Norm < tolerance);
        }

        [TestMethod]
        [DataRow(true)]
        [DataRow(false)]
        public void FitSupportsAnExponentTooLargeForMomentIndices(bool largeNumeratorExponent) {
            (Vector<Precision> u, Vector<Precision> v) = Vector<Precision>.MeshGrid(
                new Vector<Precision>(-1, 0, 1), new Vector<Precision>(0, 1));
            Vector<Precision> ys = (2 + v + u) / (1 + u / 4);
            int numeratorExponent = largeNumeratorExponent ? int.MaxValue : 1;
            int denominatorExponent = largeNumeratorExponent ? 1 : int.MaxValue;

            RationalRegression<Precision> fit = RationalRegression<Precision>.Fit([u, v], ys,
                numeratorDegrees: [[0, 0], [0, 1], [numeratorExponent, 0]], denominatorDegrees: [[denominatorExponent, 0]]);

            Assert.IsTrue((fit.NumeratorParameters - new Vector<Precision>(2, 1, 1)).Norm < tolerance);
            Assert.IsTrue((fit.DenominatorParameters - new Vector<Precision>(1, 0.25)).Norm < tolerance);
            Assert.IsTrue(Real.Abs(fit.Predict(new Vector<Precision>(-1, 2)) - 4) < tolerance);
        }

        [TestMethod]
        public void FixedConstantWithEmptyDenominatorListRetainsInputDimensions() {
            Matrix<Precision> xs = new double[,] { { -1, 0 }, { 0, 1 }, { 1, -1 } };
            Vector<Precision> ys = new(1, 2, 3);
            RationalRegression<Precision> fit = RationalRegression<Precision>.Fit(xs, ys,
                numeratorDegrees: [[0, 0]], denominatorDegrees: [], intercept: 4);

            Assert.AreEqual(new Vector<Precision>((Real)4), fit.NumeratorParameters);
            Assert.AreEqual(new Vector<Precision>(Real.One), fit.DenominatorParameters);
            Assert.AreEqual((Real)4, fit.Predict(new Vector<Precision>(3, -2)));
            Assert.AreEqual("xs", Assert.ThrowsExactly<ArgumentException>(() => fit.Predict(new Vector<Precision>(1, 2, 3))).ParamName);
            Assert.AreEqual("xs", Assert.ThrowsExactly<ArgumentException>(() => fit.Predict(Matrix<Precision>.Zero(1, 3))).ParamName);
        }

        [TestMethod]
        public void DenominatorBoundRejectsInvalidBoundsAndThreshold() {
            Matrix<Precision> xs = new double[,] { { -1, 0 }, { 0, -1 } };
            RationalRegression<Precision> model = RationalRegression<Precision>.Fit(xs, new Vector<Precision>(0.5, 0.5),
                numeratorMaxDegree: 0, denominatorMaxDegree: 1, intercept: 1);
            Vector<Precision> lower = new(0, 0), upper = new(1, 1);
            Vector<Precision> wrongSize = new(1, 2, 3);

            Assert.AreEqual("lowerBounds", Assert.ThrowsExactly<ArgumentException>(
                () => model.VerifyDenominatorLowerBound(wrongSize, upper)).ParamName);
            Assert.AreEqual("upperBounds", Assert.ThrowsExactly<ArgumentException>(
                () => model.VerifyDenominatorLowerBound(lower, wrongSize)).ParamName);
            Assert.AreEqual("lowerBounds", Assert.ThrowsExactly<ArgumentException>(
                () => model.VerifyDenominatorLowerBound(new Vector<Precision>(0, Real.NegativeInfinity), upper)).ParamName);
            Assert.AreEqual("lowerBounds", Assert.ThrowsExactly<ArgumentException>(
                () => model.VerifyDenominatorLowerBound(new Vector<Precision>(Real.Zero, null!), upper)).ParamName);
            Assert.AreEqual("upperBounds", Assert.ThrowsExactly<ArgumentException>(
                () => model.VerifyDenominatorLowerBound(lower, new Vector<Precision>(1, Real.PositiveInfinity))).ParamName);
            Assert.AreEqual("minimum", Assert.ThrowsExactly<ArgumentOutOfRangeException>(
                () => model.VerifyDenominatorLowerBound(lower, upper, minimum: Real.NaN)).ParamName);
            Assert.AreEqual("samplesPerAxis", Assert.ThrowsExactly<ArgumentOutOfRangeException>(
                () => model.VerifyDenominatorLowerBound(lower, upper, samplesPerAxis: 1)).ParamName);
        }

        [TestMethod]
        public void DenominatorBoundRejectsAnOverflowingSample() {
            (Vector<Precision> u, Vector<Precision> v) = Vector<Precision>.MeshGrid(
                new Vector<Precision>(0, 1, 2), new Vector<Precision>(0, 1));
            Vector<Precision> ys = Vector<Precision>.Fill(u.Dim, 1) / (1 + u * u + v);
            RationalRegression<Precision> model = RationalRegression<Precision>.Fit([u, v], ys,
                numeratorDegrees: [[0, 0]], denominatorDegrees: [[2, 0], [0, 1]], intercept: 1);
            Vector<Precision> point = new(Real.Ldexp(Real.One, 1_100_000_000), 0);

            Assert.IsFalse(model.VerifyDenominatorLowerBound(point, point));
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
            Real prediction = model.Predict(observations)[0];
            Assert.IsTrue(Real.Abs(prediction - (Real)548 / 3) < tolerance);
            Assert.AreEqual(prediction, model.Predict(new Vector<Precision>(2, -1)));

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
            Matrix<Precision> xs = new double[,] { { 0, 0 }, { 1, 0 }, { 0, 1 } };
            Vector<Precision> ys = new(1, 2, 3);

            Assert.AreEqual("numeratorMaxDegree", Assert.ThrowsExactly<ArgumentOutOfRangeException>(
                () => RationalRegression<Precision>.Fit(xs, ys, numeratorMaxDegree: -1, denominatorMaxDegree: 1)).ParamName);
            Assert.AreEqual("denominatorMaxDegree", Assert.ThrowsExactly<ArgumentOutOfRangeException>(
                () => RationalRegression<Precision>.Fit(xs, ys, numeratorMaxDegree: 1, denominatorMaxDegree: -1)).ParamName);
            Assert.AreEqual("denominatorMaxDegree", Assert.ThrowsExactly<ArgumentException>(
                () => RationalRegression<Precision>.Fit(xs, ys, numeratorMaxDegree: 1, denominatorMaxDegree: 2)).ParamName);
            Assert.AreEqual("denominatorDegrees", Assert.ThrowsExactly<ArgumentException>(
                () => RationalRegression<Precision>.Fit(xs, ys, numeratorDegrees: [[0, 0], [1, 0]], denominatorDegrees: [[1, 0], [0, 1]])).ParamName);
        }
    }
}

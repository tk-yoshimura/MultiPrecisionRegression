using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionRegression {
    /// <summary>A fitted polynomial regression model over one or more input variables.</summary>
    public sealed class PolynomialRegression<TPrecision> where TPrecision : struct, IConstant {
        private readonly PolynomialBasis<TPrecision> basis;
        private readonly Vector<TPrecision> parameters;

        private PolynomialRegression(PolynomialBasis<TPrecision> basis, Vector<TPrecision> parameters) {
            this.basis = basis;
            this.parameters = parameters;
        }

        /// <summary>The maximum total degree of the polynomial.</summary>
        public int MaxDegree => basis.MaxDegree;

        /// <summary>A copy of the coefficients in the same order as <see cref="GetTermNames"/>.</summary>
        /// <remarks>Explicit degree lists retain their row order. A maximum-degree fit orders terms by increasing total degree, then lexicographically by factor index.</remarks>
        public Vector<TPrecision> Parameters => basis.OrderParameters(parameters);

        /// <summary>Returns term names in coefficient order.</summary>
        /// <param name="variableNames">One name per input variable, in training order.</param>
        public string[] GetTermNames(params string[] variableNames) =>
            basis.GetTermNames(variableNames);

        /// <summary>Fits a polynomial from one vector per input variable.</summary>
        public static PolynomialRegression<TPrecision> Fit(
            Vector<TPrecision>[] xs, Vector<TPrecision> ys, int maxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(Matrix<TPrecision>.HConcat(xs), ys, maxDegree, intercept, weights);

        /// <summary>Fits a polynomial to a matrix with one row per observation and one column per input variable.</summary>
        /// <remarks>The fit estimates the constant term when the intercept is omitted. Degree zero fits only that term.</remarks>
        public static PolynomialRegression<TPrecision> Fit(
            Matrix<TPrecision> xs, Vector<TPrecision> ys, int maxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) {

            ArgumentOutOfRangeException.ThrowIfNegative(maxDegree);
            PolynomialBasis<TPrecision>.ValidateObservations(xs, ys);

            int maxTerms = intercept is null ? xs.Rows - 1 : xs.Rows;
            PolynomialBasis<TPrecision> basis = PolynomialBasis<TPrecision>.FromTotalDegree(xs.Columns, maxDegree, maxTerms, nameof(maxDegree));

            return FitCore(xs, ys, basis, intercept, weights);
        }

        /// <summary>Fits the specified monomials from one vector per input variable.</summary>
        public static PolynomialRegression<TPrecision> Fit(
            Vector<TPrecision>[] xs, Vector<TPrecision> ys, IReadOnlyList<IReadOnlyList<int>> degrees,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(Matrix<TPrecision>.HConcat(xs), ys, degrees, intercept, weights);

        /// <summary>Fits the specified monomials from a design matrix.</summary>
        /// <remarks>Each degree row gives one nonnegative exponent per input variable. An all-zero row includes the constant term. Without that row, the intercept is zero.</remarks>
        public static PolynomialRegression<TPrecision> Fit(
            Matrix<TPrecision> xs, Vector<TPrecision> ys, IReadOnlyList<IReadOnlyList<int>> degrees,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) {
            PolynomialBasis<TPrecision>.ValidateObservations(xs, ys);
            PolynomialBasis<TPrecision> basis = PolynomialBasis<TPrecision>.FromDegrees(xs.Columns, degrees, nameof(degrees));
            intercept = basis.FitIntercept(intercept);
            basis.ValidateTermCount(intercept is null ? xs.Rows - 1 : xs.Rows, nameof(degrees));

            return FitCore(xs, ys, basis, intercept, weights);
        }

        private static PolynomialRegression<TPrecision> FitCore(
            Matrix<TPrecision> xs, Vector<TPrecision> ys, PolynomialBasis<TPrecision> basis,
            MultiPrecision<TPrecision>? intercept, Vector<TPrecision>? weights) {
            Regressor<TPrecision> regressor = new(basis.Expand(xs), ys, intercept);

            return new(basis, regressor.Fit(weights));
        }

        /// <summary>Predicts a single response from input values in training order.</summary>
        public MultiPrecision<TPrecision> Predict(Vector<TPrecision> xs) => Predict(Matrix<TPrecision>.VConcat(xs))[0];

        /// <summary>Predicts one response per row using input columns in training order.</summary>
        public Vector<TPrecision> Predict(Matrix<TPrecision> xs) {
            if (xs.Columns != basis.FeatureCount) {
                throw new ArgumentException("Expected one column per input variable.", nameof(xs));
            }

            return Regressor<TPrecision>.Regress(basis.Expand(xs), parameters);
        }
    }
}

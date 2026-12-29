using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionRegression {
    /// <summary>A fitted polynomial regression model over one or more input variables.</summary>
    public sealed class PolynomialRegression<TPrecision> where TPrecision : struct, IConstant {
        private readonly int feature_count;
        private readonly (int Prefix, int Feature)[] terms;
        private readonly Vector<TPrecision> parameters;

        private PolynomialRegression(int featureCount, int maxDegree, (int Prefix, int Feature)[] terms, Vector<TPrecision> parameters) {
            this.feature_count = featureCount;
            this.terms = terms;
            this.parameters = parameters;

            MaxDegree = maxDegree;
        }

        /// <summary>The maximum total degree of the polynomial.</summary>
        public int MaxDegree { get; }

        /// <summary>A copy of the coefficients in increasing total degree, starting with the constant term.</summary>
        /// <remarks>Within a degree, terms are ordered lexicographically by their factor indices: u², uv, v² for two inputs at degree two.</remarks>
        public Vector<TPrecision> Parameters => parameters.Copy();

        /// <summary>Returns term names in coefficient order, starting with <c>1</c>.</summary>
        /// <param name="variableNames">One name per input variable, in training order.</param>
        public string[] GetTermNames(params string[] variableNames) =>
            PolynomialBasis<TPrecision>.GetTermNames(feature_count, terms, variableNames);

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
            int termCount = PolynomialBasis<TPrecision>.CountNonconstantTerms(xs.Columns, maxDegree, maxTerms, nameof(maxDegree));
            (int Prefix, int Feature)[] terms = PolynomialBasis<TPrecision>.CreateTerms(xs.Columns, termCount);
            Regressor<TPrecision> regressor = new(PolynomialBasis<TPrecision>.Expand(xs, terms), ys, intercept);

            return new(xs.Columns, maxDegree, terms, regressor.Fit(weights));
        }

        /// <summary>Predicts a single response from input values in training order.</summary>
        public MultiPrecision<TPrecision> Predict(Vector<TPrecision> xs) => Predict(Matrix<TPrecision>.VConcat(xs))[0];

        /// <summary>Predicts one response per row using input columns in training order.</summary>
        public Vector<TPrecision> Predict(Matrix<TPrecision> xs) {
            if (xs.Columns != feature_count) {
                throw new ArgumentException("Expected one column per input variable.", nameof(xs));
            }

            return Regressor<TPrecision>.Regress(PolynomialBasis<TPrecision>.Expand(xs, terms), parameters);
        }
    }
}

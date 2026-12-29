using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionRegression {
    /// <summary>A fitted ratio of two polynomials over one or more input variables.</summary>
    public sealed class RationalRegression<TPrecision> where TPrecision : struct, IConstant {
        private readonly int feature_count;
        private readonly (int Prefix, int Feature)[] terms;
        private readonly Vector<TPrecision> numerator_parameters, denominator_parameters;

        private RationalRegression(
            int featureCount, int numeratorMaxDegree, int denominatorMaxDegree,
            (int Prefix, int Feature)[] terms, Vector<TPrecision> numeratorParameters, Vector<TPrecision> denominatorParameters) {
            this.feature_count = featureCount;
            this.terms = terms;
            this.numerator_parameters = numeratorParameters;
            this.denominator_parameters = denominatorParameters;

            NumeratorMaxDegree = numeratorMaxDegree;
            DenominatorMaxDegree = denominatorMaxDegree;
        }

        /// <summary>The maximum total degree of the numerator.</summary>
        public int NumeratorMaxDegree { get; }

        /// <summary>The maximum total degree of the denominator.</summary>
        public int DenominatorMaxDegree { get; }

        /// <summary>A copy of the numerator coefficients in polynomial regression order, starting with the constant term.</summary>
        public Vector<TPrecision> NumeratorParameters => numerator_parameters.Copy();

        /// <summary>A copy of the denominator coefficients in polynomial regression order, starting with the fixed constant one.</summary>
        public Vector<TPrecision> DenominatorParameters => denominator_parameters.Copy();

        /// <summary>Returns the numerator and denominator term names in their respective coefficient orders, each starting with <c>1</c>.</summary>
        /// <param name="variableNames">One name per input variable, in training order.</param>
        public (string[] Numerator, string[] Denominator) GetTermNames(params string[] variableNames) {
            string[] names = PolynomialBasis<TPrecision>.GetTermNames(feature_count, terms, variableNames);
            
            return (names[..numerator_parameters.Dim], names[..denominator_parameters.Dim]);
        }

        /// <summary>Checks the denominator at evenly spaced grid points in a closed box.</summary>
        /// <param name="lowerBounds">Finite lower bounds for the input variables, in training order.</param>
        /// <param name="upperBounds">Finite upper bounds for the input variables, in training order.</param>
        /// <param name="minimum">The inclusive lower bound for the denominator. Defaults to zero.</param>
        /// <param name="samplesPerAxis">The number of points along each nonconstant axis, including both endpoints.</param>
        /// <returns>True if every sampled denominator is finite and at least the minimum.</returns>
        public bool VerifyDenominatorLowerBound(
            Vector<TPrecision> lowerBounds, Vector<TPrecision> upperBounds,
            MultiPrecision<TPrecision>? minimum = null, int samplesPerAxis = 17) {
            ArgumentNullException.ThrowIfNull(lowerBounds);
            ArgumentNullException.ThrowIfNull(upperBounds);
            ArgumentOutOfRangeException.ThrowIfLessThan(samplesPerAxis, 2);

            if (lowerBounds.Dim != feature_count) {
                throw new ArgumentException("Expected one lower bound per input variable.", nameof(lowerBounds));
            }

            if (upperBounds.Dim != feature_count) {
                throw new ArgumentException("Expected one upper bound per input variable.", nameof(upperBounds));
            }

            MultiPrecision<TPrecision> threshold = minimum ?? MultiPrecision<TPrecision>.Zero;

            if (!MultiPrecision<TPrecision>.IsFinite(threshold)) {
                throw new ArgumentOutOfRangeException(nameof(minimum), "Expected a finite minimum.");
            }

            for (int axis = 0; axis < feature_count; axis++) {
                MultiPrecision<TPrecision> lower = lowerBounds[axis], upper = upperBounds[axis];
                if (lower is null || !MultiPrecision<TPrecision>.IsFinite(lower)) {
                    throw new ArgumentException("Expected finite lower bounds.", nameof(lowerBounds));
                }
                if (upper is null || !MultiPrecision<TPrecision>.IsFinite(upper) || upper < lower) {
                    throw new ArgumentException("Upper bounds must be finite and at least their lower bounds.", nameof(upperBounds));
                }
            }

            if (denominator_parameters.Dim == 1) {
                return denominator_parameters[0] >= threshold;
            }

            Matrix<TPrecision> point = Matrix<TPrecision>.Zero(1, feature_count);
            (int Prefix, int Feature)[] denominatorTerms = terms[..(denominator_parameters.Dim - 1)];
            return CheckAxis(0);

            bool CheckAxis(int axis) {
                if (axis == feature_count) {
                    Matrix<TPrecision> basis = PolynomialBasis<TPrecision>.Expand(point, denominatorTerms);
                    MultiPrecision<TPrecision> value = Regressor<TPrecision>.Regress(basis, denominator_parameters)[0];
                    return MultiPrecision<TPrecision>.IsFinite(value) && value >= threshold;
                }

                MultiPrecision<TPrecision> lower = lowerBounds[axis], upper = upperBounds[axis];

                point[0, axis] = lower;

                if (lower == upper) {
                    return CheckAxis(axis + 1);
                }
                if (!CheckAxis(axis + 1)) {
                    return false;
                }

                for (int i = 1; i < samplesPerAxis - 1; i++) {
                    MultiPrecision<TPrecision> fraction = (MultiPrecision<TPrecision>)i / (samplesPerAxis - 1);
                    point[0, axis] = lower * (1 - fraction) + upper * fraction;
                    if (!CheckAxis(axis + 1)) {
                        return false;
                    }
                }

                point[0, axis] = upper;
                return CheckAxis(axis + 1);
            }
        }

        /// <summary>Fits a rational function from one vector per input variable.</summary>
        public static RationalRegression<TPrecision> Fit(
            Vector<TPrecision>[] xs, Vector<TPrecision> ys, int numeratorMaxDegree, int denominatorMaxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(Matrix<TPrecision>.HConcat(xs), ys, numeratorMaxDegree, denominatorMaxDegree, intercept, weights);

        /// <summary>Fits a rational function to a matrix with one row per observation and one column per input variable.</summary>
        /// <remarks>
        /// The fit minimizes weighted squared residuals of <c>P(x) - y Q(x)</c> with <c>Q(0) = 1</c>.
        /// When supplied, the intercept fixes <c>P(0)</c> and thus the predicted response at the origin.
        /// </remarks>
        public static RationalRegression<TPrecision> Fit(
            Matrix<TPrecision> xs, Vector<TPrecision> ys, int numeratorMaxDegree, int denominatorMaxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) {

            ArgumentOutOfRangeException.ThrowIfNegative(numeratorMaxDegree);
            ArgumentOutOfRangeException.ThrowIfNegative(denominatorMaxDegree);
            PolynomialBasis<TPrecision>.ValidateObservations(xs, ys);

            int maxTerms = intercept is null ? xs.Rows - 1 : xs.Rows;
            int numeratorTerms = PolynomialBasis<TPrecision>.CountNonconstantTerms(
                xs.Columns, numeratorMaxDegree, maxTerms, nameof(numeratorMaxDegree));
            int denominatorTerms = PolynomialBasis<TPrecision>.CountNonconstantTerms(
                xs.Columns, denominatorMaxDegree, maxTerms - numeratorTerms, nameof(denominatorMaxDegree));
            (int Prefix, int Feature)[] terms = PolynomialBasis<TPrecision>.CreateTerms(xs.Columns, Math.Max(numeratorTerms, denominatorTerms));
            Matrix<TPrecision> basis = PolynomialBasis<TPrecision>.Expand(xs, terms);

            // Rearrange P(x) - y Q(x) = 0 as P(x) - y (Q(x) - 1) = y.
            MultiPrecision<TPrecision>[,] design = new MultiPrecision<TPrecision>[xs.Rows, numeratorTerms + denominatorTerms];
            for (int row = 0; row < xs.Rows; row++) {
                for (int column = 0; column < numeratorTerms; column++) {
                    design[row, column] = basis[row, column];
                }

                MultiPrecision<TPrecision> negativeResponse = -ys[row];

                for (int column = 0; column < denominatorTerms; column++) {
                    design[row, numeratorTerms + column] = negativeResponse * basis[row, column];
                }
            }

            Regressor<TPrecision> regressor = new(new Matrix<TPrecision>(design), ys, intercept);
            Vector<TPrecision> parameters = regressor.Fit(weights);
            int split = numeratorTerms + 1;
            Vector<TPrecision> numerator = parameters[..split];
            Vector<TPrecision> denominator = Vector<TPrecision>.Concat(MultiPrecision<TPrecision>.One, parameters[split..]);

            return new(xs.Columns, numeratorMaxDegree, denominatorMaxDegree, terms, numerator, denominator);
        }

        /// <summary>Predicts a single response from input values in training order.</summary>
        public MultiPrecision<TPrecision> Predict(Vector<TPrecision> xs) => Predict(Matrix<TPrecision>.VConcat(xs))[0];

        /// <summary>Predicts one response per row by dividing its numerator by its denominator.</summary>
        public Vector<TPrecision> Predict(Matrix<TPrecision> xs) {
            if (xs.Columns != feature_count) {
                throw new ArgumentException("Expected one column per input variable.", nameof(xs));
            }

            Matrix<TPrecision> basis = PolynomialBasis<TPrecision>.Expand(xs, terms);
            Vector<TPrecision> numerator = Regressor<TPrecision>.Regress(basis[.., ..(numerator_parameters.Dim - 1)], numerator_parameters);
            Vector<TPrecision> denominator = Regressor<TPrecision>.Regress(basis[.., ..(denominator_parameters.Dim - 1)], denominator_parameters);
            
            return numerator / denominator;
        }
    }
}

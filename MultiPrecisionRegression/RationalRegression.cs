using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionRegression {
    /// <summary>A fitted ratio of two polynomials over one or more input variables.</summary>
    public sealed class RationalRegression<TPrecision> where TPrecision : struct, IConstant {
        private readonly SumTable<TPrecision> sum_table;
        private readonly PolynomialBasis<TPrecision> numerator_basis, denominator_basis;
        private readonly Vector<TPrecision> numerator_parameters, denominator_parameters;

        /// <summary>Fits a rational function of the requested degrees using a reusable sum table.</summary>
        public RationalRegression(
            SumTable<TPrecision> sumTable, int numeratorMaxDegree, int denominatorMaxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) {
            ArgumentNullException.ThrowIfNull(sumTable);
            sum_table = sumTable;
            (numerator_basis, denominator_basis) = CreateTotalDegreeBases(numeratorMaxDegree, denominatorMaxDegree, intercept);
            (numerator_parameters, denominator_parameters) = FitParameters(intercept, weights);
        }

        /// <summary>Fits the specified numerator and nonconstant denominator terms using a reusable sum table.</summary>
        public RationalRegression(
            SumTable<TPrecision> sumTable, IReadOnlyList<IReadOnlyList<int>> numeratorDegrees, IReadOnlyList<IReadOnlyList<int>> denominatorDegrees,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) {
            ArgumentNullException.ThrowIfNull(sumTable);
            sum_table = sumTable;
            (numerator_basis, denominator_basis, intercept) = CreateSpecifiedBases(numeratorDegrees, denominatorDegrees, intercept);
            (numerator_parameters, denominator_parameters) = FitParameters(intercept, weights);
        }

        /// <summary>The maximum total degree of the numerator.</summary>
        public int NumeratorMaxDegree => numerator_basis.MaxDegree;

        /// <summary>The maximum total degree of the denominator.</summary>
        public int DenominatorMaxDegree => denominator_basis.MaxDegree;

        /// <summary>A copy of the numerator coefficients in the same order as the numerator term names.</summary>
        public Vector<TPrecision> NumeratorParameters => numerator_basis.OrderParameters(numerator_parameters);

        /// <summary>A copy of the denominator coefficients in the same order as the denominator term names, including the fixed constant one.</summary>
        public Vector<TPrecision> DenominatorParameters => denominator_basis.OrderParameters(denominator_parameters);

        /// <summary>Returns the numerator and denominator term names in their respective coefficient orders.</summary>
        /// <param name="variableNames">One name per input variable, in training order.</param>
        public (string[] Numerator, string[] Denominator) GetTermNames(params string[] variableNames) =>
            (numerator_basis.GetTermNames(variableNames), denominator_basis.GetTermNames(variableNames));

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

            int featureCount = denominator_basis.FeatureCount;
            if (lowerBounds.Dim != featureCount) {
                throw new ArgumentException("Expected one lower bound per input variable.", nameof(lowerBounds));
            }

            if (upperBounds.Dim != featureCount) {
                throw new ArgumentException("Expected one upper bound per input variable.", nameof(upperBounds));
            }

            MultiPrecision<TPrecision> threshold = minimum ?? MultiPrecision<TPrecision>.Zero;

            if (!MultiPrecision<TPrecision>.IsFinite(threshold)) {
                throw new ArgumentOutOfRangeException(nameof(minimum), "Expected a finite minimum.");
            }

            for (int axis = 0; axis < featureCount; axis++) {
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

            Vector<TPrecision> point = Vector<TPrecision>.Zero(featureCount);
            return CheckAxis(0);

            bool CheckAxis(int axis) {
                if (axis == featureCount) {
                    MultiPrecision<TPrecision> value = denominator_basis.EvaluatePoint(point, denominator_parameters);
                    return MultiPrecision<TPrecision>.IsFinite(value) && value >= threshold;
                }

                MultiPrecision<TPrecision> lower = lowerBounds[axis], upper = upperBounds[axis];

                point[axis] = lower;

                if (lower == upper) {
                    return CheckAxis(axis + 1);
                }
                if (!CheckAxis(axis + 1)) {
                    return false;
                }

                for (int i = 1; i < samplesPerAxis - 1; i++) {
                    MultiPrecision<TPrecision> fraction = (MultiPrecision<TPrecision>)i / (samplesPerAxis - 1);
                    point[axis] = lower * (1 - fraction) + upper * fraction;
                    if (!CheckAxis(axis + 1)) {
                        return false;
                    }
                }

                point[axis] = upper;
                return CheckAxis(axis + 1);
            }
        }

        /// <summary>Fits a rational function using cached powers and moments for the same inputs.</summary>
        /// <remarks>Omitting weights uses the table's default weights.</remarks>
        public static RationalRegression<TPrecision> Fit(
            SumTable<TPrecision> sumTable, int numeratorMaxDegree, int denominatorMaxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            new(sumTable, numeratorMaxDegree, denominatorMaxDegree, intercept, weights);

        /// <summary>Fits the specified terms using cached powers and moments for the same inputs.</summary>
        public static RationalRegression<TPrecision> Fit(
            SumTable<TPrecision> sumTable, IReadOnlyList<IReadOnlyList<int>> numeratorDegrees, IReadOnlyList<IReadOnlyList<int>> denominatorDegrees,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            new(sumTable, numeratorDegrees, denominatorDegrees, intercept, weights);

        /// <summary>Fits a rational function from one vector per input variable.</summary>
        public static RationalRegression<TPrecision> Fit(
            Vector<TPrecision>[] xs, Vector<TPrecision> ys, int numeratorMaxDegree, int denominatorMaxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(new SumTable<TPrecision>(xs, ys), numeratorMaxDegree, denominatorMaxDegree, intercept, weights);

        /// <summary>Fits a rational function to a matrix with one row per observation and one column per input variable.</summary>
        /// <remarks>
        /// The fit minimizes weighted squared residuals of <c>P(x) - y Q(x)</c> with <c>Q(0) = 1</c>.
        /// When supplied, the intercept fixes <c>P(0)</c> and thus the predicted response at the origin.
        /// </remarks>
        public static RationalRegression<TPrecision> Fit(
            Matrix<TPrecision> xs, Vector<TPrecision> ys, int numeratorMaxDegree, int denominatorMaxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(new SumTable<TPrecision>(xs, ys), numeratorMaxDegree, denominatorMaxDegree, intercept, weights);

        /// <summary>Fits a rational function with explicit numerator and nonconstant denominator terms from one vector per input variable.</summary>
        public static RationalRegression<TPrecision> Fit(
            Vector<TPrecision>[] xs, Vector<TPrecision> ys,
            IReadOnlyList<IReadOnlyList<int>> numeratorDegrees, IReadOnlyList<IReadOnlyList<int>> denominatorDegrees,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(new SumTable<TPrecision>(xs, ys), numeratorDegrees, denominatorDegrees, intercept, weights);

        /// <summary>Fits a rational function with explicit numerator and denominator exponent rows.</summary>
        /// <remarks>
        /// Each row gives one nonnegative exponent per input variable. A numerator without an all-zero row has a zero intercept.
        /// The denominator constant is fixed at one and is prepended automatically.
        /// </remarks>
        /// <exception cref="ArgumentException">The denominator degree list contains an all-zero row.</exception>
        public static RationalRegression<TPrecision> Fit(
            Matrix<TPrecision> xs, Vector<TPrecision> ys,
            IReadOnlyList<IReadOnlyList<int>> numeratorDegrees, IReadOnlyList<IReadOnlyList<int>> denominatorDegrees,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(new SumTable<TPrecision>(xs, ys), numeratorDegrees, denominatorDegrees, intercept, weights);

        private (PolynomialBasis<TPrecision> Numerator, PolynomialBasis<TPrecision> Denominator) CreateTotalDegreeBases(
            int numeratorMaxDegree, int denominatorMaxDegree, MultiPrecision<TPrecision>? intercept) {
            ArgumentOutOfRangeException.ThrowIfNegative(numeratorMaxDegree);
            ArgumentOutOfRangeException.ThrowIfNegative(denominatorMaxDegree);
            int maxTerms = intercept is null ? sum_table.ObservationCount - 1 : sum_table.ObservationCount;
            PolynomialBasis<TPrecision> numerator = PolynomialBasis<TPrecision>.FromTotalDegree(
                sum_table.FeatureCount, numeratorMaxDegree, maxTerms, nameof(numeratorMaxDegree));
            PolynomialBasis<TPrecision> denominator = PolynomialBasis<TPrecision>.FromTotalDegree(
                sum_table.FeatureCount, denominatorMaxDegree, maxTerms - numerator.NonconstantCount, nameof(denominatorMaxDegree));

            return (numerator, denominator);
        }

        private (PolynomialBasis<TPrecision> Numerator, PolynomialBasis<TPrecision> Denominator, MultiPrecision<TPrecision>? Intercept) CreateSpecifiedBases(
            IReadOnlyList<IReadOnlyList<int>> numeratorDegrees, IReadOnlyList<IReadOnlyList<int>> denominatorDegrees, MultiPrecision<TPrecision>? intercept) {
            PolynomialBasis<TPrecision> numeratorBasis = PolynomialBasis<TPrecision>.FromDegrees(sum_table.FeatureCount, numeratorDegrees, nameof(numeratorDegrees));
            PolynomialBasis<TPrecision> denominatorBasis = PolynomialBasis<TPrecision>.FromDegrees(sum_table.FeatureCount, denominatorDegrees, nameof(denominatorDegrees), implicitConstant: true);
            intercept = numeratorBasis.FitIntercept(intercept);

            int maxTerms = intercept is null ? sum_table.ObservationCount - 1 : sum_table.ObservationCount;
            numeratorBasis.ValidateTermCount(maxTerms, nameof(numeratorDegrees));
            denominatorBasis.ValidateTermCount(maxTerms - numeratorBasis.NonconstantCount, nameof(denominatorDegrees));

            return (numeratorBasis, denominatorBasis, intercept);
        }

        private (Vector<TPrecision> Numerator, Vector<TPrecision> Denominator) FitParameters(
            MultiPrecision<TPrecision>? intercept, Vector<TPrecision>? weights) {
            SumTable<TPrecision>.Snapshot sums = sum_table.CaptureWeights(weights);
            int[][] numerator = numerator_basis.GetNonconstantExponents(), denominator = denominator_basis.GetNonconstantExponents();
            if (numerator.Length == 0 && denominator.Length == 0 && intercept is not null) {
                return (new Vector<TPrecision>(intercept), new Vector<TPrecision>(MultiPrecision<TPrecision>.One));
            }

            if (PolynomialBasis<TPrecision>.CanAddExponents(numerator) && PolynomialBasis<TPrecision>.CanAddExponents(denominator)) {
                int[][] numeratorTerms = intercept is null ? [new int[sum_table.FeatureCount], .. numerator] : numerator;
                var (matrix, target) = GenerateTable(sums, numeratorTerms, denominator, intercept);
                Vector<TPrecision> parameters = Matrix<TPrecision>.SolvePositiveSymmetric(matrix, target, enable_check_symmetric: false);
                if (Vector<TPrecision>.IsFinite(parameters)) {
                    if (intercept is not null) {
                        parameters = Vector<TPrecision>.Concat(intercept, parameters);
                    }
                    return SplitParameters(parameters, numerator.Length);
                }
            }

            var (numeratorEvaluation, denominatorEvaluation) = PolynomialBasis<TPrecision>.PreparePair(sum_table, numerator_basis, denominator_basis);
            Vector<TPrecision> response = sum_table.Y;
            Vector<TPrecision> fitted = Regressor<TPrecision>.FitRows(numerator.Length + denominator.Length, response, intercept, sums.Weights,
                (row, values) => {
                    PolynomialBasis<TPrecision>.Evaluation.ReadPair(row, numeratorEvaluation, denominatorEvaluation);
                    for (int i = 0; i < numerator.Length; i++) {
                        values[i] = numeratorEvaluation[i];
                    }

                    MultiPrecision<TPrecision> negativeResponse = -response[row];
                    for (int i = 0; i < denominator.Length; i++) {
                        values[numerator.Length + i] = negativeResponse * denominatorEvaluation[i];
                    }
                });
            return SplitParameters(fitted, numerator.Length);
        }

        private static (Matrix<TPrecision> Matrix, Vector<TPrecision> Target) GenerateTable(
            SumTable<TPrecision>.Snapshot sums, int[][] numerator, int[][] denominator, MultiPrecision<TPrecision>? intercept) {
            int dimension = numerator.Length + denominator.Length;
            Matrix<TPrecision> matrix = Matrix<TPrecision>.Zero(dimension);
            Vector<TPrecision> target = Vector<TPrecision>.Zero(dimension);
            bool subtractIntercept = intercept is not null && !MultiPrecision<TPrecision>.IsZero(intercept);

            for (int i = 0; i < numerator.Length; i++) {
                for (int j = i; j < numerator.Length; j++) {
                    int[] exponents = PolynomialBasis<TPrecision>.AddExponents(numerator[i], numerator[j]);
                    matrix[i, j] = matrix[j, i] = sums[exponents, 0];
                }

                target[i] = sums[numerator[i], 1];
                if (subtractIntercept) {
                    target[i] -= intercept! * sums[numerator[i], 0];
                }
            }

            // The denominator columns of the linearized system are -y times their monomials.
            for (int i = 0; i < denominator.Length; i++) {
                int row = numerator.Length + i;
                for (int j = 0; j < numerator.Length; j++) {
                    int[] exponents = PolynomialBasis<TPrecision>.AddExponents(denominator[i], numerator[j]);
                    matrix[row, j] = matrix[j, row] = -sums[exponents, 1];
                }
                for (int j = i; j < denominator.Length; j++) {
                    int column = numerator.Length + j;
                    int[] exponents = PolynomialBasis<TPrecision>.AddExponents(denominator[i], denominator[j]);
                    matrix[row, column] = matrix[column, row] = sums[exponents, 2];
                }

                MultiPrecision<TPrecision> moment = sums[denominator[i], 2];
                if (subtractIntercept) {
                    moment -= intercept! * sums[denominator[i], 1];
                }
                target[row] = -moment;
            }

            return (matrix, target);
        }

        private static (Vector<TPrecision> Numerator, Vector<TPrecision> Denominator) SplitParameters(Vector<TPrecision> parameters, int numeratorTerms) {
            int split = numeratorTerms + 1;
            Vector<TPrecision> denominator = Vector<TPrecision>.Zero(parameters.Dim - split + 1);
            denominator[0] = MultiPrecision<TPrecision>.One;
            for (int i = 1; i < denominator.Dim; i++) {
                denominator[i] = parameters[split + i - 1];
            }

            return (parameters[..split], denominator);
        }

        /// <summary>Predicts a single response from input values in training order.</summary>
        public MultiPrecision<TPrecision> Predict(Vector<TPrecision> xs) {
            if (xs.Dim != numerator_basis.FeatureCount) {
                throw new ArgumentException("Expected one value per input variable.", nameof(xs));
            }

            var evaluations = PolynomialBasis<TPrecision>.PreparePair(new SumTable<TPrecision>(xs), numerator_basis, denominator_basis);
            return PredictRow(0, evaluations);
        }

        /// <summary>Predicts one response per row by dividing its numerator by its denominator.</summary>
        public Vector<TPrecision> Predict(Matrix<TPrecision> xs) {
            if (xs.Columns != numerator_basis.FeatureCount) {
                throw new ArgumentException("Expected one column per input variable.", nameof(xs));
            }

            var evaluations = PolynomialBasis<TPrecision>.PreparePair(new SumTable<TPrecision>(xs), numerator_basis, denominator_basis);
            Vector<TPrecision> predictions = Vector<TPrecision>.Zero(xs.Rows);
            for (int row = 0; row < predictions.Dim; row++) {
                predictions[row] = PredictRow(row, evaluations);
            }

            return predictions;
        }

        private MultiPrecision<TPrecision> PredictRow(
            int row, (PolynomialBasis<TPrecision>.Evaluation Numerator, PolynomialBasis<TPrecision>.Evaluation Denominator) evaluations) {
            PolynomialBasis<TPrecision>.Evaluation.ReadPair(row, evaluations.Numerator, evaluations.Denominator);
            return evaluations.Numerator.Evaluate(numerator_parameters) / evaluations.Denominator.Evaluate(denominator_parameters);
        }
    }
}

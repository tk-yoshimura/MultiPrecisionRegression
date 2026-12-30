using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionRegression {
    /// <summary>A fitted polynomial regression model over one or more input variables.</summary>
    public sealed class PolynomialRegression<TPrecision> where TPrecision : struct, IConstant {
        private readonly SumTable<TPrecision> sum_table;
        private readonly PolynomialBasis<TPrecision> basis;
        private readonly Vector<TPrecision> parameters;

        /// <summary>Fits a polynomial of the requested total degree using a reusable sum table.</summary>
        public PolynomialRegression(
            SumTable<TPrecision> sumTable, int maxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) {
            ArgumentNullException.ThrowIfNull(sumTable);
            sum_table = sumTable;
            basis = CreateTotalDegreeBasis(maxDegree, intercept);
            parameters = FitParameters(intercept, weights);
        }

        /// <summary>Fits the specified monomials using a reusable sum table.</summary>
        public PolynomialRegression(
            SumTable<TPrecision> sumTable, IReadOnlyList<IReadOnlyList<int>> degrees,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) {
            ArgumentNullException.ThrowIfNull(sumTable);
            sum_table = sumTable;
            (basis, intercept) = CreateSpecifiedBasis(degrees, intercept);
            parameters = FitParameters(intercept, weights);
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

        /// <summary>Fits a polynomial using cached powers and moments for the same inputs.</summary>
        /// <remarks>Omitting weights uses the table's default weights.</remarks>
        public static PolynomialRegression<TPrecision> Fit(
            SumTable<TPrecision> sumTable, int maxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            new(sumTable, maxDegree, intercept, weights);

        /// <summary>Fits the specified monomials using cached powers and moments for the same inputs.</summary>
        public static PolynomialRegression<TPrecision> Fit(
            SumTable<TPrecision> sumTable, IReadOnlyList<IReadOnlyList<int>> degrees,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            new(sumTable, degrees, intercept, weights);

        /// <summary>Fits a polynomial from one vector per input variable.</summary>
        public static PolynomialRegression<TPrecision> Fit(
            Vector<TPrecision>[] xs, Vector<TPrecision> ys, int maxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(new SumTable<TPrecision>(xs, ys), maxDegree, intercept, weights);

        /// <summary>Fits a polynomial to a matrix with one row per observation and one column per input variable.</summary>
        /// <remarks>The fit estimates the constant term when the intercept is omitted. Degree zero fits only that term.</remarks>
        public static PolynomialRegression<TPrecision> Fit(
            Matrix<TPrecision> xs, Vector<TPrecision> ys, int maxDegree,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(new SumTable<TPrecision>(xs, ys), maxDegree, intercept, weights);

        /// <summary>Fits the specified monomials from one vector per input variable.</summary>
        public static PolynomialRegression<TPrecision> Fit(
            Vector<TPrecision>[] xs, Vector<TPrecision> ys, IReadOnlyList<IReadOnlyList<int>> degrees,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(new SumTable<TPrecision>(xs, ys), degrees, intercept, weights);

        /// <summary>Fits the specified monomials from a design matrix.</summary>
        /// <remarks>Each degree row gives one nonnegative exponent per input variable. An all-zero row includes the constant term. Without that row, the intercept is zero.</remarks>
        public static PolynomialRegression<TPrecision> Fit(
            Matrix<TPrecision> xs, Vector<TPrecision> ys, IReadOnlyList<IReadOnlyList<int>> degrees,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            Fit(new SumTable<TPrecision>(xs, ys), degrees, intercept, weights);

        private PolynomialBasis<TPrecision> CreateTotalDegreeBasis(int maxDegree, MultiPrecision<TPrecision>? intercept) {
            ArgumentOutOfRangeException.ThrowIfNegative(maxDegree);
            int maxTerms = intercept is null ? sum_table.ObservationCount - 1 : sum_table.ObservationCount;
            return PolynomialBasis<TPrecision>.FromTotalDegree(sum_table.FeatureCount, maxDegree, maxTerms, nameof(maxDegree));
        }

        private (PolynomialBasis<TPrecision> Basis, MultiPrecision<TPrecision>? Intercept) CreateSpecifiedBasis(
            IReadOnlyList<IReadOnlyList<int>> degrees, MultiPrecision<TPrecision>? intercept) {
            PolynomialBasis<TPrecision> basis = PolynomialBasis<TPrecision>.FromDegrees(sum_table.FeatureCount, degrees, nameof(degrees));
            intercept = basis.FitIntercept(intercept);
            basis.ValidateTermCount(intercept is null ? sum_table.ObservationCount - 1 : sum_table.ObservationCount, nameof(degrees));

            return (basis, intercept);
        }

        private Vector<TPrecision> FitParameters(MultiPrecision<TPrecision>? intercept, Vector<TPrecision>? weights) {
            SumTable<TPrecision>.Snapshot sums = sum_table.CaptureWeights(weights);
            int[][] exponents = basis.GetNonconstantExponents();
            if (exponents.Length == 0 && intercept is not null) {
                return new Vector<TPrecision>(intercept);
            }

            if (PolynomialBasis<TPrecision>.CanAddExponents(exponents)) {
                int[][] terms = intercept is null ? [new int[sum_table.FeatureCount], .. exponents] : exponents;
                var (matrix, target) = GenerateTable(sums, terms, intercept);
                Vector<TPrecision> parameters = Matrix<TPrecision>.SolvePositiveSymmetric(matrix, target, enable_check_symmetric: false);
                if (Vector<TPrecision>.IsFinite(parameters)) {
                    return intercept is null ? parameters : Vector<TPrecision>.Concat(intercept, parameters);
                }
            }

            PolynomialBasis<TPrecision>.Evaluation evaluation = basis.Prepare(sum_table);
            return Regressor<TPrecision>.FitRows(exponents.Length, sum_table.Y, intercept, sums.Weights, (row, values) => {
                evaluation.ReadRow(row);
                for (int column = 0; column < values.Length; column++) {
                    values[column] = evaluation[column];
                }
            });
        }

        private static (Matrix<TPrecision> Matrix, Vector<TPrecision> Target) GenerateTable(
            SumTable<TPrecision>.Snapshot sums, int[][] terms, MultiPrecision<TPrecision>? intercept) {
            Matrix<TPrecision> matrix = Matrix<TPrecision>.Zero(terms.Length);
            Vector<TPrecision> target = Vector<TPrecision>.Zero(terms.Length);
            bool subtractIntercept = intercept is not null && !MultiPrecision<TPrecision>.IsZero(intercept);

            for (int i = 0; i < terms.Length; i++) {
                for (int j = i; j < terms.Length; j++) {
                    int[] exponents = PolynomialBasis<TPrecision>.AddExponents(terms[i], terms[j]);
                    matrix[i, j] = matrix[j, i] = sums[exponents, 0];
                }

                target[i] = sums[terms[i], 1];
                if (subtractIntercept) {
                    target[i] -= intercept! * sums[terms[i], 0];
                }
            }

            return (matrix, target);
        }

        /// <summary>Predicts a single response from input values in training order.</summary>
        public MultiPrecision<TPrecision> Predict(Vector<TPrecision> xs) {
            if (xs.Dim != basis.FeatureCount) {
                throw new ArgumentException("Expected one value per input variable.", nameof(xs));
            }

            return basis.EvaluatePoint(xs, parameters);
        }

        /// <summary>Predicts one response per row using input columns in training order.</summary>
        public Vector<TPrecision> Predict(Matrix<TPrecision> xs) {
            if (xs.Columns != basis.FeatureCount) {
                throw new ArgumentException("Expected one column per input variable.", nameof(xs));
            }

            PolynomialBasis<TPrecision>.Evaluation evaluation = basis.Prepare(new SumTable<TPrecision>(xs));
            Vector<TPrecision> predictions = Vector<TPrecision>.Zero(xs.Rows);
            for (int row = 0; row < predictions.Dim; row++) {
                evaluation.ReadRow(row);
                predictions[row] = evaluation.Evaluate(parameters);
            }

            return predictions;
        }
    }
}

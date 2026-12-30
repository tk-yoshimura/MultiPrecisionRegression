using MultiPrecision;
using MultiPrecisionAlgebra;
using System.Diagnostics;

namespace MultiPrecisionRegression {
    /// <summary>Fits a least-squares regression to a design matrix.</summary>
    [DebuggerDisplay("{ToString(),nq}")]
    public class Regressor<TPrecision> where TPrecision : struct, IConstant {
        internal delegate void DesignRow(int row, Span<MultiPrecision<TPrecision>> values);

        /// <summary>The design matrix, with one row per observation and one column per feature.</summary>
        public Matrix<TPrecision> X { get; }

        /// <summary>The observed response values.</summary>
        public Vector<TPrecision> Y { get; }

        /// <summary>The number of observations.</summary>
        public int N => X.Rows;

        /// <summary>The number of parameters, including the intercept.</summary>
        public int Features => X.Columns + 1;

        private readonly MultiPrecision<TPrecision>? intercept;

        /// <summary>Creates a regressor from one vector per feature.</summary>
        public Regressor(Vector<TPrecision>[] xs, Vector<TPrecision> ys, MultiPrecision<TPrecision>? intercept = null)
            : this(Matrix<TPrecision>.HConcat(xs), ys, intercept, ownsDesign: true) { }

        /// <summary>Creates a regressor from a design matrix. The intercept is estimated if omitted.</summary>
        public Regressor(Matrix<TPrecision> xs, Vector<TPrecision> ys, MultiPrecision<TPrecision>? intercept = null)
            : this(xs, ys, intercept, ownsDesign: false) { }

        private Regressor(Matrix<TPrecision> xs, Vector<TPrecision> ys, MultiPrecision<TPrecision>? intercept, bool ownsDesign) {
            if (xs.Rows != ys.Dim) {
                throw new ArgumentException("Expected one response per observation.", nameof(ys));
            }

            X = ownsDesign ? xs : xs.Copy();
            Y = ys.Copy();
            this.intercept = intercept;
        }

        /// <summary>Fits the model with optional observation weights and returns the intercept followed by the feature coefficients.</summary>
        /// <remarks>A unique fit requires linearly independent fitted columns over the observations with positive weights.</remarks>
        public virtual Vector<TPrecision> Fit(Vector<TPrecision>? weights = null) => FitDesign(X, Y, intercept, weights);

        internal static void ValidateFeatureVectors(Vector<TPrecision>[] xs, Vector<TPrecision> ys) {
            ArgumentNullException.ThrowIfNull(xs);
            ArgumentNullException.ThrowIfNull(ys);
            if (xs.Length == 0 || xs[0] is null || xs[0].Dim == 0) {
                throw new ArgumentException("Expected at least one observation and one input variable.", nameof(xs));
            }

            int observations = xs[0].Dim;
            foreach (Vector<TPrecision> feature in xs) {
                if (feature is null || feature.Dim != observations) {
                    throw new ArgumentException("Feature vectors must have the same observation count.", nameof(xs));
                }
            }
            if (ys.Dim != observations) {
                throw new ArgumentException("Expected one response per observation.", nameof(ys));
            }
        }

        internal static Vector<TPrecision> FitDesign(
            Matrix<TPrecision> xs, Vector<TPrecision> ys, MultiPrecision<TPrecision>? intercept, Vector<TPrecision>? weights) {
            if (xs.Rows != ys.Dim) {
                throw new ArgumentException("Expected one response per observation.", nameof(ys));
            }

            return FitRows(xs.Columns, ys, intercept, weights, (row, values) => {
                for (int column = 0; column < values.Length; column++) {
                    values[column] = xs[row, column];
                }
            });
        }

        internal static Vector<TPrecision> FitRows(
            int featureCount, Vector<TPrecision> ys, MultiPrecision<TPrecision>? intercept, Vector<TPrecision>? weights, DesignRow readRow) {
            if (weights is not null && weights.Dim != ys.Dim) {
                throw new ArgumentException("Expected one weight per observation.", nameof(weights));
            }

            if (intercept is not null && featureCount == 0) {
                return new Vector<TPrecision>(intercept);
            }
            ArgumentOutOfRangeException.ThrowIfZero(ys.Dim, nameof(ys));

            int offset = intercept is null ? 1 : 0;
            int dimension = featureCount + offset;
            Matrix<TPrecision> gram = Matrix<TPrecision>.Zero(dimension);
            Vector<TPrecision> target = Vector<TPrecision>.Zero(dimension);
            MultiPrecision<TPrecision>[] values = new MultiPrecision<TPrecision>[dimension];
            Span<MultiPrecision<TPrecision>> features = values.AsSpan(offset);
            if (offset > 0) {
                values[0] = MultiPrecision<TPrecision>.One;
            }

            for (int row = 0; row < ys.Dim; row++) {
                readRow(row, features);
                MultiPrecision<TPrecision> response = intercept is null ? ys[row] : ys[row] - intercept;
                for (int i = 0; i < dimension; i++) {
                    MultiPrecision<TPrecision> weighted = weights is null ? values[i] : values[i] * weights[row];
                    target[i] += weighted * response;
                    for (int j = 0; j <= i; j++) {
                        gram[i, j] += weighted * values[j];
                    }
                }
            }
            for (int i = 0; i < dimension; i++) {
                for (int j = 0; j < i; j++) {
                    gram[j, i] = gram[i, j];
                }
            }

            Vector<TPrecision> parameters = Matrix<TPrecision>.SolvePositiveSymmetric(gram, target, enable_check_symmetric: false);
            return intercept is null ? parameters : Vector<TPrecision>.Concat(intercept, parameters);
        }

        /// <summary>Returns the unweighted sum of squared residuals.</summary>
        public MultiPrecision<TPrecision> Cost(Vector<TPrecision> parameters) => Error(parameters).SquareNorm;

        /// <summary>Returns the predicted value minus the observed value for each observation.</summary>
        public Vector<TPrecision> Error(Vector<TPrecision> parameters) => Regress(X, parameters) - Y;

        /// <summary>Predicts one response per row using the supplied parameters.</summary>
        public static Vector<TPrecision> Regress(Matrix<TPrecision> xs, Vector<TPrecision> parameters) {
            if (parameters.Dim != xs.Columns + 1) {
                throw new ArgumentException("Expected an intercept and one coefficient per feature.", nameof(parameters));
            }

            Vector<TPrecision> predictions = Vector<TPrecision>.Zero(xs.Rows);
            for (int row = 0; row < xs.Rows; row++) {
                MultiPrecision<TPrecision> sum = MultiPrecision<TPrecision>.Zero;
                for (int column = 0; column < xs.Columns; column++) {
                    sum += xs[row, column] * parameters[column + 1];
                }
                predictions[row] = sum + parameters[0];
            }

            return predictions;
        }

        public override string ToString() => $"{nameof(Regressor<TPrecision>)} ({N}x{Features})";
    }
}

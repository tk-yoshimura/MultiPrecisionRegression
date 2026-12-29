using MultiPrecision;
using MultiPrecisionAlgebra;
using System.Diagnostics;

namespace MultiPrecisionRegression {
    /// <summary>Fits a least-squares regression to a design matrix.</summary>
    [DebuggerDisplay("{ToString(),nq}")]
    public class Regressor<TPrecision> where TPrecision : struct, IConstant {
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
            : this(Matrix<TPrecision>.HConcat(xs), ys, intercept) { }

        /// <summary>Creates a regressor from a design matrix. The intercept is estimated if omitted.</summary>
        public Regressor(Matrix<TPrecision> xs, Vector<TPrecision> ys, MultiPrecision<TPrecision>? intercept = null) {
            if (xs.Rows != ys.Dim) {
                throw new ArgumentException("Expected one response per observation.", nameof(ys));
            }

            X = xs.Copy();
            Y = ys.Copy();
            this.intercept = intercept;
        }

        /// <summary>Fits the model with optional observation weights and returns the intercept followed by the feature coefficients.</summary>
        /// <remarks>A unique fit requires linearly independent fitted columns over the observations with positive weights.</remarks>
        public virtual Vector<TPrecision> Fit(Vector<TPrecision>? weights = null) {
            if (weights is not null && weights.Dim != N) {
                throw new ArgumentException("Expected one weight per observation.", nameof(weights));
            }

            if (intercept is not null && X.Columns == 0) {
                return new Vector<TPrecision>(intercept);
            }

            Matrix<TPrecision> design = intercept is null
                ? Matrix<TPrecision>.HConcat(Matrix<TPrecision>.Fill(N, 1, MultiPrecision<TPrecision>.One), X)
                : X;
            Vector<TPrecision> targets = intercept is null ? Y : Y - intercept;
            Matrix<TPrecision> transpose = design.T;

            if (weights is not null) {
                for (int row = 0; row < transpose.Rows; row++) {
                    for (int i = 0; i < N; i++) {
                        transpose[row, i] *= weights[i];
                    }
                }
            }

            Vector<TPrecision> parameters = Matrix<TPrecision>.SolvePositiveSymmetric(
                transpose * design, transpose * targets, enable_check_symmetric: false);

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

            return xs * parameters[1..] + parameters[0];
        }

        public override string ToString() => $"{nameof(Regressor<TPrecision>)} ({N}x{Features})";
    }
}

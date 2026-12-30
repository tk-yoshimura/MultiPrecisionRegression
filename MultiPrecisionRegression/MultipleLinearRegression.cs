using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionRegression {
    /// <summary>A fitted multiple linear regression model.</summary>
    public sealed class MultipleLinearRegression<TPrecision> where TPrecision : struct, IConstant {
        private readonly Vector<TPrecision> parameters;

        private MultipleLinearRegression(Vector<TPrecision> parameters) {
            this.parameters = parameters;
        }

        /// <summary>A copy of the intercept followed by the feature coefficients.</summary>
        public Vector<TPrecision> Parameters => parameters.Copy();

        /// <summary>Fits a model from one vector per feature.</summary>
        public static MultipleLinearRegression<TPrecision> Fit(
            Vector<TPrecision>[] xs, Vector<TPrecision> ys,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) {
            Regressor<TPrecision>.ValidateFeatureVectors(xs, ys);
            return new(Regressor<TPrecision>.FitRows(xs.Length, ys, intercept, weights, (row, values) => {
                for (int column = 0; column < values.Length; column++) {
                    values[column] = xs[column][row];
                }
            }));
        }

        /// <summary>Fits a model from a matrix with one row per observation and one column per feature.</summary>
        public static MultipleLinearRegression<TPrecision> Fit(
            Matrix<TPrecision> xs, Vector<TPrecision> ys,
            MultiPrecision<TPrecision>? intercept = null, Vector<TPrecision>? weights = null) =>
            new(Regressor<TPrecision>.FitDesign(xs, ys, intercept, weights));

        /// <summary>Predicts a single response from feature values in training order.</summary>
        public MultiPrecision<TPrecision> Predict(Vector<TPrecision> xs) {
            if (xs.Dim != parameters.Dim - 1) {
                throw new ArgumentException("Expected one value per feature.", nameof(xs));
            }

            MultiPrecision<TPrecision> sum = MultiPrecision<TPrecision>.Zero;
            for (int feature = 0; feature < xs.Dim; feature++) {
                sum += xs[feature] * parameters[feature + 1];
            }

            return sum + parameters[0];
        }

        /// <summary>Predicts one response per row of the design matrix.</summary>
        public Vector<TPrecision> Predict(Matrix<TPrecision> xs) => Regressor<TPrecision>.Regress(xs, parameters);
    }
}

using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionRegression {
    internal static class PolynomialBasis<TPrecision> where TPrecision : struct, IConstant {
        internal static void ValidateObservations(Matrix<TPrecision> xs, Vector<TPrecision> ys) {
            if (xs.Rows == 0 || xs.Columns == 0) {
                throw new ArgumentException("Expected at least one observation and one input variable.", nameof(xs));
            }
            if (xs.Rows != ys.Dim) {
                throw new ArgumentException("Expected one response per observation.", nameof(ys));
            }
        }

        internal static int CountNonconstantTerms(int featureCount, int maxDegree, int maxTerms, string degreeParameterName) {
            // The number of terms including the constant is binomial(featureCount + maxDegree, maxDegree).
            int factors = Math.Min(featureCount, maxDegree);
            long offset = Math.Max(featureCount, maxDegree);
            long count = 1;

            for (int i = 1; i <= factors; i++) {
                count = count * (offset + i) / i;
                if (count - 1 > maxTerms) {
                    throw new ArgumentException("The requested degrees require more fitted coefficients than observations.", degreeParameterName);
                }
            }

            return (int)(count - 1);
        }

        internal static (int Prefix, int Feature)[] CreateTerms(int featureCount, int termCount) {
            (int Prefix, int Feature)[] terms = new (int, int)[termCount];
            if (termCount == 0) {
                return terms;
            }

            for (int feature = 0; feature < featureCount; feature++) {
                terms[feature] = (-1, feature);
            }

            // Visit shorter products first and append only factors at or after the last factor.
            int next = featureCount;
            for (int prefix = 0; next < termCount; prefix++) {
                for (int feature = terms[prefix].Feature; feature < featureCount; feature++) {
                    terms[next++] = (prefix, feature);
                }
            }

            return terms;
        }

        internal static string[] GetTermNames(int featureCount, (int Prefix, int Feature)[] terms, string[] variableNames) {
            ArgumentNullException.ThrowIfNull(variableNames);
            if (variableNames.Length != featureCount || variableNames.Any(string.IsNullOrWhiteSpace)) {
                throw new ArgumentException("Expected one nonblank name per input variable.", nameof(variableNames));
            }

            string[] names = new string[terms.Length + 1];
            names[0] = "1";

            for (int term = 0; term < terms.Length; term++) {
                (int prefix, int feature) = terms[term];
                int exponent = 1;
                while (prefix >= 0 && terms[prefix].Feature == feature) {
                    exponent++;
                    prefix = terms[prefix].Prefix;
                }

                string factor = variableNames[feature];
                if (exponent > 1) {
                    factor = FormattableString.Invariant($"{factor}^{exponent}");
                }

                names[term + 1] = prefix < 0 ? factor : names[prefix + 1] + factor;
            }

            return names;
        }

        internal static Matrix<TPrecision> Expand(Matrix<TPrecision> xs, (int Prefix, int Feature)[] terms) {
            MultiPrecision<TPrecision>[,] design = new MultiPrecision<TPrecision>[xs.Rows, terms.Length];

            for (int row = 0; row < xs.Rows; row++) {
                for (int column = 0; column < terms.Length; column++) {
                    (int prefix, int feature) = terms[column];

                    MultiPrecision<TPrecision> value = xs[row, feature];

                    design[row, column] = prefix < 0 ? value : design[row, prefix] * value;
                }
            }

            return new Matrix<TPrecision>(design);
        }
    }
}

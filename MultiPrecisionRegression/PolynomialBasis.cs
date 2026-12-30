using MultiPrecision;
using MultiPrecisionAlgebra;

namespace MultiPrecisionRegression {
    internal sealed class PolynomialBasis<TPrecision> where TPrecision : struct, IConstant {
        private readonly (int Prefix, int Feature, int Exponent)[] products;
        private readonly int[] columns;
        private readonly int constant_index;
        private readonly bool is_complete;

        private PolynomialBasis(
            int featureCount, int maxDegree, (int Prefix, int Feature, int Exponent)[] products,
            int[] columns, int constantIndex, bool isComplete = false) {
            FeatureCount = featureCount;
            MaxDegree = maxDegree;
            this.products = products;
            this.columns = columns;
            constant_index = constantIndex;
            is_complete = isComplete;
        }

        internal int FeatureCount { get; }

        internal int MaxDegree { get; }

        internal int NonconstantCount => columns.Length;

        internal static PolynomialBasis<TPrecision> FromTotalDegree(int featureCount, int maxDegree, int maxTerms, string parameterName) {
            int termCount = CountNonconstantTerms(featureCount, maxDegree, maxTerms, parameterName);
            (int Prefix, int Feature, int Exponent)[] products = new (int, int, int)[termCount];
            if (termCount == 0) {
                return new(featureCount, maxDegree, products, [], 0, isComplete: true);
            }

            for (int feature = 0; feature < featureCount; feature++) {
                products[feature] = (-1, feature, 1);
            }

            // Visit shorter products first and append only factors at or after the last factor.
            int next = featureCount;
            for (int prefix = 0; next < termCount; prefix++) {
                for (int feature = products[prefix].Feature; feature < featureCount; feature++) {
                    products[next++] = (prefix, feature, 1);
                }
            }

            return new(featureCount, maxDegree, products, Enumerable.Range(0, termCount).ToArray(), 0, isComplete: true);
        }

        internal static PolynomialBasis<TPrecision> FromDegrees(int featureCount, IReadOnlyList<IReadOnlyList<int>> degrees, string parameterName, bool implicitConstant = false) {
            ArgumentNullException.ThrowIfNull(degrees, parameterName);

            List<(int Prefix, int Feature, int Exponent)> products = [];
            Dictionary<(int Prefix, int Feature, int Exponent), int> productIndices = [];
            List<int> columns = [];
            HashSet<int> seenTerms = [];
            int constantIndex = -1, maxDegree = 0;

            for (int term = 0; term < degrees.Count; term++) {
                IReadOnlyList<int> exponents = degrees[term];
                if (exponents is null || exponents.Count != featureCount) {
                    throw new ArgumentException("Expected one exponent per input variable in each term.", parameterName);
                }

                int prefix = -1;
                long totalDegree = 0;
                for (int feature = 0; feature < featureCount; feature++) {
                    int exponent = exponents[feature];
                    if (exponent < 0) {
                        throw new ArgumentException("Exponents must be nonnegative.", parameterName);
                    }
                    if (exponent == 0) {
                        continue;
                    }

                    totalDegree += exponent;
                    if (totalDegree > int.MaxValue) {
                        throw new ArgumentException("The total degree of a term exceeds Int32.MaxValue.", parameterName);
                    }

                    var product = (prefix, feature, exponent);
                    if (!productIndices.TryGetValue(product, out int index)) {
                        index = products.Count;
                        productIndices.Add(product, index);
                        products.Add(product);
                    }
                    prefix = index;
                }

                if (!seenTerms.Add(prefix)) {
                    throw new ArgumentException("Duplicate exponent rows are not allowed.", parameterName);
                }

                if (prefix < 0) {
                    if (implicitConstant) {
                        throw new ArgumentException("Specify only nonconstant denominator terms. The denominator constant is fixed at one.", parameterName);
                    }
                    constantIndex = term;
                }
                else {
                    columns.Add(prefix);
                }
                maxDegree = Math.Max(maxDegree, (int)totalDegree);
            }

            if (implicitConstant) {
                constantIndex = 0;
            }

            return new(featureCount, maxDegree, [.. products], [.. columns], constantIndex);
        }

        internal MultiPrecision<TPrecision>? FitIntercept(MultiPrecision<TPrecision>? intercept) {
            if (constant_index >= 0) {
                return intercept;
            }
            if (intercept is not null && !MultiPrecision<TPrecision>.IsZero(intercept)) {
                throw new ArgumentException("A nonzero intercept requires a constant term in the degree list.", nameof(intercept));
            }

            return MultiPrecision<TPrecision>.Zero;
        }

        internal void ValidateTermCount(int maxTerms, string parameterName) {
            if (NonconstantCount > maxTerms) {
                throw new ArgumentException("The requested degrees require more fitted coefficients than observations.", parameterName);
            }
        }

        private static int CountNonconstantTerms(int featureCount, int maxDegree, int maxTerms, string parameterName) {
            // The number of terms including the constant is binomial(featureCount + maxDegree, maxDegree).
            int factors = Math.Min(featureCount, maxDegree);
            long offset = Math.Max(featureCount, maxDegree);
            long count = 1;

            for (int i = 1; i <= factors; i++) {
                count = count * (offset + i) / i;
                if (count - 1 > maxTerms) {
                    throw new ArgumentException("The requested degrees require more fitted coefficients than observations.", parameterName);
                }
            }

            return (int)(count - 1);
        }

        // The least-squares solver returns the constant first, even when it is fixed at zero.
        internal Vector<TPrecision> OrderParameters(Vector<TPrecision> parameters) {
            if (constant_index < 0) {
                return parameters[1..];
            }

            Vector<TPrecision> ordered = parameters.Copy();
            for (int i = 0; i < constant_index; i++) {
                ordered[i] = parameters[i + 1];
            }
            ordered[constant_index] = parameters[0];

            return ordered;
        }

        internal string[] GetTermNames(string[] variableNames) {
            ArgumentNullException.ThrowIfNull(variableNames);
            if (variableNames.Length != FeatureCount || variableNames.Any(string.IsNullOrWhiteSpace)) {
                throw new ArgumentException("Expected one nonblank name per input variable.", nameof(variableNames));
            }

            string[] productNames = new string[products.Length];
            for (int term = 0; term < products.Length; term++) {
                (int prefix, int feature, int exponent) = products[term];
                while (prefix >= 0 && products[prefix].Feature == feature) {
                    exponent += products[prefix].Exponent;
                    prefix = products[prefix].Prefix;
                }

                string factor = variableNames[feature];
                if (exponent > 1) {
                    factor = FormattableString.Invariant($"{factor}^{exponent}");
                }

                productNames[term] = prefix < 0 ? factor : productNames[prefix] + factor;
            }

            string[] names = new string[NonconstantCount + (constant_index < 0 ? 0 : 1)];
            for (int column = 0; column < NonconstantCount; column++) {
                int index = constant_index >= 0 && column >= constant_index ? column + 1 : column;
                names[index] = productNames[columns[column]];
            }
            if (constant_index >= 0) {
                names[constant_index] = "1";
            }

            return names;
        }

        internal int[][] GetNonconstantExponents() {
            int[][] exponents = new int[NonconstantCount][];
            for (int column = 0; column < NonconstantCount; column++) {
                int[] row = new int[FeatureCount];
                for (int term = columns[column]; term >= 0; term = products[term].Prefix) {
                    var (_, feature, exponent) = products[term];
                    row[feature] += exponent;
                }

                exponents[column] = row;
            }

            return exponents;
        }

        internal static bool CanAddExponents(int[][] exponents) =>
            exponents.All(term => term.All(exponent => exponent <= int.MaxValue / 2));

        internal static int[] AddExponents(int[] left, int[] right) {
            int[] result = new int[left.Length];
            for (int feature = 0; feature < result.Length; feature++) {
                result[feature] = left[feature] + right[feature];
            }

            return result;
        }

        internal static (Evaluation First, Evaluation Second) PreparePair(
            SumTable<TPrecision> sumTable, PolynomialBasis<TPrecision> first, PolynomialBasis<TPrecision> second) {
            // Complete bases share the same column order up to the smaller degree.
            if (first.is_complete && second.is_complete) {
                PolynomialBasis<TPrecision> larger = first.NonconstantCount >= second.NonconstantCount ? first : second;
                Evaluation evaluation = larger.Prepare(sumTable);
                return (evaluation, evaluation);
            }

            return (first.Prepare(sumTable), second.Prepare(sumTable));
        }

        internal Evaluation Prepare(SumTable<TPrecision> sumTable) => new(this, sumTable);

        internal MultiPrecision<TPrecision> EvaluatePoint(Vector<TPrecision> point, Vector<TPrecision> parameters) {
            Evaluation evaluation = Prepare(new SumTable<TPrecision>(point));
            evaluation.ReadRow(0);
            return evaluation.Evaluate(parameters);
        }

        internal sealed class Evaluation {
            private readonly PolynomialBasis<TPrecision> basis;
            private readonly Vector<TPrecision>[] factors;
            private readonly MultiPrecision<TPrecision>[] values;

            internal Evaluation(PolynomialBasis<TPrecision> basis, SumTable<TPrecision> sumTable) {
                this.basis = basis;
                factors = new Vector<TPrecision>[basis.products.Length];
                values = new MultiPrecision<TPrecision>[basis.products.Length];
                for (int term = 0; term < factors.Length; term++) {
                    var (_, feature, exponent) = basis.products[term];
                    factors[term] = sumTable.GetFeaturePower(feature, exponent);
                }
            }

            internal MultiPrecision<TPrecision> this[int column] => values[basis.columns[column]];

            internal void ReadRow(int row) {
                for (int term = 0; term < factors.Length; term++) {
                    int prefix = basis.products[term].Prefix;
                    MultiPrecision<TPrecision> value = factors[term][row];
                    values[term] = prefix < 0 ? value : values[prefix] * value;
                }
            }

            internal static void ReadPair(int row, Evaluation first, Evaluation second) {
                first.ReadRow(row);
                if (!ReferenceEquals(first, second)) {
                    second.ReadRow(row);
                }
            }

            internal MultiPrecision<TPrecision> Evaluate(Vector<TPrecision> parameters) {
                MultiPrecision<TPrecision> sum = MultiPrecision<TPrecision>.Zero;
                for (int column = 0; column < parameters.Dim - 1; column++) {
                    sum += this[column] * parameters[column + 1];
                }

                return sum + parameters[0];
            }
        }
    }
}

using MultiPrecision;
using MultiPrecisionAlgebra;
using System.Collections.Concurrent;

namespace MultiPrecisionRegression {
    /// <summary>Caches powers and weighted moments for a fixed set of regression observations.</summary>
    public sealed class SumTable<N> where N : struct, IConstant {
        private readonly List<List<Vector<N>>> xss = [], ys = [];
        private ConcurrentDictionary<(IReadOnlyList<int> xns, int yn), MultiPrecision<N>> table = new(MomentComparer.instance);
        private readonly ConcurrentDictionary<(List<Vector<N>> Powers, int Exponent), Vector<N>> sparse_powers = new();
        private readonly Lock weight_lock = new();
        private Vector<N>? w;

        /// <summary>Creates a table for one input variable.</summary>
        public SumTable(Vector<N> x, Vector<N> y) : this([x], y) { }

        /// <summary>Creates a table from one vector per input variable.</summary>
        public SumTable(Vector<N>[] xs, Vector<N> ys) {
            Regressor<N>.ValidateFeatureVectors(xs, ys);
            foreach (Vector<N> feature in xs) {
                xss.Add([feature.Copy()]);
            }
            this.ys.Add([ys.Copy()]);
            ObservationCount = ys.Dim;
        }

        /// <summary>Copies the observations from a matrix with one column per input variable.</summary>
        public SumTable(Matrix<N> xs, Vector<N> ys) : this(ValidateObservations(xs, ys)) {
            this.ys.Add([ys.Copy()]);
        }

        internal SumTable(Matrix<N> xs) {
            ArgumentNullException.ThrowIfNull(xs);
            for (int feature = 0; feature < xs.Columns; feature++) {
                xss.Add([xs.Vertical(feature)]);
            }
            ObservationCount = xs.Rows;
        }

        internal SumTable(Vector<N> point) {
            for (int feature = 0; feature < point.Dim; feature++) {
                xss.Add([new Vector<N>(point[feature])]);
            }
            ObservationCount = 1;
        }

        private static Matrix<N> ValidateObservations(Matrix<N> xs, Vector<N> ys) {
            ArgumentNullException.ThrowIfNull(xs);
            ArgumentNullException.ThrowIfNull(ys);
            if (xs.Rows == 0 || xs.Columns == 0) {
                throw new ArgumentException("Expected at least one observation and one input variable.", nameof(xs));
            }
            if (xs.Rows != ys.Dim) {
                throw new ArgumentException("Expected one response per observation.", nameof(ys));
            }

            return xs;
        }

        /// <summary>The number of input variables.</summary>
        public int FeatureCount => xss.Count;

        /// <summary>The number of observations.</summary>
        public int ObservationCount { get; }

        internal Vector<N> Y => GetPower(ys[0], 1);

        /// <summary>The default observation weights. Changing them starts a new moment cache.</summary>
        public Vector<N>? W {
            get {
                lock (weight_lock) {
                    return w?.Copy();
                }
            }
            set {
                Vector<N>? weights = CopyWeights(value);
                lock (weight_lock) {
                    w = weights;
                    table = new(MomentComparer.instance);
                }
            }
        }

        /// <summary>Returns the weighted sum of the input monomial times the specified power of the response.</summary>
        public MultiPrecision<N> this[IReadOnlyList<int> xns, int yn] {
            get {
                ArgumentNullException.ThrowIfNull(xns);
                ArgumentOutOfRangeException.ThrowIfNegative(yn);
                int[] exponents = [.. xns];
                if (exponents.Length != FeatureCount || exponents.Any(exponent => exponent < 0)) {
                    throw new ArgumentException("Expected one nonnegative exponent per input variable.", nameof(xns));
                }

                return CaptureWeights(null)[exponents, yn];
            }
        }

        private Vector<N>? CopyWeights(Vector<N>? weights) {
            if (weights is not null && weights.Dim != ObservationCount) {
                throw new ArgumentException("Expected one weight per observation.", nameof(weights));
            }

            return weights?.Copy();
        }

        internal Snapshot CaptureWeights(Vector<N>? weights) {
            if (weights is not null) {
                return new(this, CopyWeights(weights), new(MomentComparer.instance));
            }

            lock (weight_lock) {
                return new(this, w, table);
            }
        }

        internal readonly struct Snapshot(
            SumTable<N> source, Vector<N>? weights,
            ConcurrentDictionary<(IReadOnlyList<int> xns, int yn), MultiPrecision<N>> moments) {
            internal Vector<N>? Weights { get; } = weights;

            internal MultiPrecision<N> this[IReadOnlyList<int> xns, int yn] => source.GetSum(moments, Weights, xns, yn);
        }

        private MultiPrecision<N> GetSum(
            ConcurrentDictionary<(IReadOnlyList<int> xns, int yn), MultiPrecision<N>> moments,
            Vector<N>? weights, IReadOnlyList<int> xns, int yn) =>
            moments.GetOrAdd((xns, yn), static (key, state) => state.Table.ComputeSum(key.xns, key.yn, state.Weights),
                (Table: this, Weights: weights));

        private MultiPrecision<N> ComputeSum(IReadOnlyList<int> xns, int yn, Vector<N>? weights) {
            List<Vector<N>> factors = [];
            for (int feature = 0; feature < xns.Count; feature++) {
                if (xns[feature] > 0) {
                    factors.Add(GetFeaturePower(feature, xns[feature]));
                }
            }
            if (yn > 0) {
                factors.Add(GetPower(ys[0], yn));
            }
            if (weights is not null) {
                factors.Add(weights);
            }

            return factors.Count switch {
                0 => ObservationCount,
                1 => factors[0].Sum,
                _ => Products().Sum(),
            };

            IEnumerable<MultiPrecision<N>> Products() {
                for (int row = 0; row < ObservationCount; row++) {
                    MultiPrecision<N> product = factors[0][row];
                    for (int factor = 1; factor < factors.Count; factor++) {
                        product *= factors[factor][row];
                    }
                    yield return product;
                }
            }
        }

        internal Vector<N> GetFeaturePower(int feature, int exponent) => GetPower(xss[feature], exponent);

        private Vector<N> GetPower(List<Vector<N>> powers, int exponent) {
            lock (powers) {
                return GetCachedPower(powers, exponent);
            }
        }

        private Vector<N> GetCachedPower(List<Vector<N>> powers, int exponent) {
            if (exponent <= powers.Count) {
                return powers[exponent - 1];
            }

            var key = (powers, exponent);
            if (!sparse_powers.TryGetValue(key, out Vector<N>? power)) {
                // Split the exponent the same way regardless of which other powers were requested first.
                int left = exponent / 2, right = exponent - left;
                power = GetCachedPower(powers, left) * GetCachedPower(powers, right);
                if (exponent - 1 > powers.Count) {
                    sparse_powers[key] = power;
                }
            }

            if (exponent - 1 == powers.Count) {
                powers.Add(power);
                sparse_powers.TryRemove(key, out _);
            }

            return power;
        }

        private sealed class MomentComparer : IEqualityComparer<(IReadOnlyList<int> xns, int yn)> {
            internal static readonly MomentComparer instance = new();

            public bool Equals((IReadOnlyList<int> xns, int yn) left, (IReadOnlyList<int> xns, int yn) right) =>
                left.yn == right.yn && left.xns.SequenceEqual(right.xns);

            public int GetHashCode((IReadOnlyList<int> xns, int yn) key) {
                HashCode hash = new();
                hash.Add(key.yn);
                foreach (int exponent in key.xns) {
                    hash.Add(exponent);
                }
                return hash.ToHashCode();
            }
        }
    }
}

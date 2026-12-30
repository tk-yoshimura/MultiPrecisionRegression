# MultiPrecisionRegression

Least-squares regression with multiprecision floating-point arithmetic, including multiple linear, polynomial, and rational regression. 

## Requirement

- .NET 10.0
- [MultiPrecision](https://github.com/tk-yoshimura/MultiPrecision)
- [MultiPrecisionAlgebra](https://github.com/tk-yoshimura/MultiPrecisionAlgebra)
- [MultiPrecisionCurveFitting](https://github.com/tk-yoshimura/MultiPrecisionCurveFitting)

## Install

[Download DLL](https://github.com/tk-yoshimura/MultiPrecisionRegression/releases)\
[Download NuGet package](https://www.nuget.org/packages/TYoshimura.MultiPrecision.Regression/)

## Usage

### Multiple linear regression

Pass one vector per feature, or a design matrix with one row per observation. `Fit` accepts optional observation `weights` and an `intercept` value. Omitting `intercept` estimates it from the data.

```csharp
using System;
using MultiPrecision;
using MultiPrecisionAlgebra;
using MultiPrecisionRegression;

Vector<Pow2.N8> u = new(0, 1, 0, 1);
Vector<Pow2.N8> v = new(0, 0, 1, 1);
Vector<Pow2.N8> y = 1 + 2 * u - 3 * v;

var model = MultipleLinearRegression<Pow2.N8>.Fit([u, v], y);
Console.WriteLine(model.Parameters);
Console.WriteLine(model.Predict(new Vector<Pow2.N8>(2, 3)));
```

`Parameters` starts with the intercept, followed by the coefficients in feature order. Use `Regressor<TPrecision>` to fit a design matrix directly and compute residuals or their sum of squares.

### Polynomial regression

`maxDegree` sets the maximum total degree, including mixed terms. `GetTermNames` returns the names in coefficient order.

```csharp
using System;
using MultiPrecision;
using MultiPrecisionAlgebra;
using MultiPrecisionRegression;

Vector<Pow2.N8> u = new(0, 0, 0, 1, 1, 2);
Vector<Pow2.N8> v = new(0, 1, 2, 0, 1, 0);
Vector<Pow2.N8> y = 1 + 2 * u + 3 * v + u * u + u * v + v * v;

var model = PolynomialRegression<Pow2.N8>.Fit([u, v], y, maxDegree: 2);
Console.WriteLine(string.Join(", ", model.GetTermNames("u", "v")));
// 1, u, v, u^2, uv, v^2

Vector<Pow2.N8> sparseY = 1 + 2 * v + u * u * v * v * v;
var sparseModel = PolynomialRegression<Pow2.N8>.Fit([u, v], sparseY,
    degrees: [[0, 0], [0, 1], [2, 3]]);
Console.WriteLine(string.Join(", ", sparseModel.GetTermNames("u", "v")));
// 1, v, u^2v^3
Console.WriteLine(sparseModel.Parameters);
Console.WriteLine(sparseModel.Predict(new Vector<Pow2.N8>(2, 3)));
```

With `degrees`, each row gives one nonnegative integer exponent per input variable, in input order. For `[u, v]`, `[0, 1]` selects `v` and `[2, 3]` selects `u^2v^3`. Coefficients follow the row order. An all-zero row selects the constant term, which can be fixed with `intercept`. Omitting that row fixes the intercept at zero.

### Rational regression

Set the numerator and denominator degrees separately. The fit fixes `Q(0) = 1` and minimizes the weighted sum of squared residuals `P(x) - y Q(x)`.
Use `numeratorDegrees` and `denominatorDegrees` to select monomials by exponent row. The fixed denominator constant `1` is prepended automatically. An all-zero row in `denominatorDegrees` raises `ArgumentException`. Pass an empty denominator list for `Q(x) = 1`.

```csharp
using System;
using MultiPrecision;
using MultiPrecisionAlgebra;
using MultiPrecisionRegression;

Vector<Pow2.N8> x = new(0, 1, 2, 3, 4);
Vector<Pow2.N8> y = (2 + 3 * x + 5 * x * x) / (1 + 2 * x);

var model = RationalRegression<Pow2.N8>.Fit([x], y,
    numeratorMaxDegree: 2, denominatorMaxDegree: 1);
Console.WriteLine(model.NumeratorParameters);
Console.WriteLine(model.DenominatorParameters);

Vector<Pow2.N8> lower = new double[] { 0 };
Vector<Pow2.N8> upper = new double[] { 4 };
Console.WriteLine(model.VerifyDenominatorLowerBound(lower, upper));
```

`VerifyDenominatorLowerBound` checks the denominator at grid points, with a default threshold of zero and 17 points per varying axis. Set `minimum` to require a positive margin or `samplesPerAxis` to change the grid density.

#### Select numerator and denominator terms

The two lists can select different terms. In this example the numerator contains `v` and `u^2v^3`, and the denominator contains `1` and `u`. Each coefficient vector follows its corresponding term names.

```csharp
using System;
using MultiPrecision;
using MultiPrecisionAlgebra;
using MultiPrecisionRegression;

Vector<Pow2.N8> u = new(0, 1, 2, 0, 1, 2);
Vector<Pow2.N8> v = new(1, 1, 1, 2, 2, 2);
Vector<Pow2.N8> y = (2 * v + u * u * v * v * v) / (1 + 2 * u);

var model = RationalRegression<Pow2.N8>.Fit([u, v], y,
    numeratorDegrees: [[0, 1], [2, 3]],
    denominatorDegrees: [[1, 0]]);

var (numeratorTerms, denominatorTerms) = model.GetTermNames("u", "v");
Console.WriteLine(string.Join(", ", numeratorTerms));   // v, u^2v^3
Console.WriteLine(string.Join(", ", denominatorTerms)); // 1, u
Console.WriteLine(model.NumeratorParameters);
Console.WriteLine(model.DenominatorParameters);
Console.WriteLine(model.Predict(new Vector<Pow2.N8>(3, 2)));
```

### Reuse a sum table across fits

Create one `SumTable` for the observations and pass it to each `Fit` call. The polynomial and rational fits below share cached powers and sums as their degrees change.

```csharp
using System;
using MultiPrecision;
using MultiPrecisionAlgebra;
using MultiPrecisionRegression;

Vector<Pow2.N8> x = new(0, 1, 2, 3, 4, 5, 6);
Vector<Pow2.N8> y = (2 + 3 * x + 5 * x * x) / (1 + 2 * x + 4 * x * x);
var sumTable = new SumTable<Pow2.N8>(x, y);

foreach (int degree in new[] { 1, 2 }) {
    var model = PolynomialRegression<Pow2.N8>.Fit(sumTable, maxDegree: degree);
    Console.WriteLine($"Polynomial degree {degree} coefficients {model.Parameters}");
}

foreach (var (numeratorDegree, denominatorDegree) in new[] { (1, 1), (2, 2) }) {
    var model = RationalRegression<Pow2.N8>.Fit(sumTable,
        numeratorMaxDegree: numeratorDegree, denominatorMaxDegree: denominatorDegree);
    Console.WriteLine($"Rational degrees ({numeratorDegree}, {denominatorDegree}) coefficients " +
        $"{model.NumeratorParameters} / {model.DenominatorParameters}");
}
```

Set `sumTable.W` to share default weights across fits. Changing `W` clears the cached sums and retains the cached powers. Passing `weights` directly to `Fit` applies them to that fit.

## Licence

[MIT](LICENSE)

## Author

[T. Yoshimura](https://github.com/tk-yoshimura)

# Perceptron with Quadratic Feature Transformation (Python)

A perceptron implemented from scratch in NumPy, trained on three 2D datasets in two versions: on the raw features (linear boundary) and on quadratic features [x₁, x₂, x₁², x₂², x₁x₂]. The comparison shows how a feature map lets a linear model learn boundaries it otherwise can't.

**Author:** [Raghda Al-Taei](https://www.linkedin.com/in/raghda-merry-al-taei-030738120) · M.Sc. Computer Engineering (AI)

## Method

- **Perceptron rule:** y = sign(w·x + b). Weights start at zero and are updated only on misclassified points, until every point is correct or the iteration limit is reached.
- **Quadratic transformation:** each point (x₁, x₂) is mapped to (x₁, x₂, x₁², x₂², x₁x₂). The perceptron stays linear in the new 5-D space, but its boundary is a curve in the original 2-D space.

## Results

![Linear vs. quadratic perceptron on three datasets](images/linear_vs_quadratic_boundaries.png)

Each row is one dataset. Columns: linear boundary · quadratic boundary · misclassified points (yellow) under the quadratic model.

| Dataset | Linear perceptron | Quadratic perceptron |
|---|---|---|
| d1 | Doesn't settle on a separating line within the iteration limit (boundary falls outside the data) | Separates both classes, with no misclassified points |
| d2 | Separates the classes | Separates the classes |
| d3 | Line cuts through both classes | Separates almost all points (a few misclassified at the class edges) |

**Takeaways**
- A plain perceptron only converges when a straight line can separate the classes.
- Adding squared and interaction terms gives the same simple learning rule a curved boundary, the same idea behind kernel methods and hidden layers in neural networks.

Full write-up: [report (PDF)](docs/Understanding%20the%20Perceptron%20and%20the%20Need%20for%20Quadratic%20Transformation.pdf)

## How to run

```bash
pip install numpy pandas matplotlib openpyxl
jupyter notebook perceptron_quadratic_transform.ipynb
```

The notebook reads `data/d1.xlsx`, `data/d2.xlsx` and `data/d3.xlsx`.

## Possible extensions

Add a learning-rate schedule or the pocket algorithm, so the linear model keeps its best weights on non-separable data. Then compare against logistic regression and a one-hidden-layer MLP.

*Part of a series of neural network projects, documented in 2025.*

More projects: [github.com/raghdafaris](https://github.com/raghdafaris)

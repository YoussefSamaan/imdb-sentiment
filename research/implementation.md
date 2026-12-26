# Original implementation · COMP 551

Selected cells from [MiniProject3.ipynb](notebooks/MiniProject3.ipynb). These excerpts preserve the original code and depend on the notebook’s imports and state. Cell indices start at zero. For a standalone implementation, see [scratch.py](../scratch.py).

## Naive Bayes · cell 9

```python
# 0 is negative and 1 is positive
class NBC:
    def __init__(self):
        # Create an instance of the CountVectorizer class
        self.vectorizer = CountVectorizer(strip_accents = 'unicode',        # Clean the data
                                 stop_words = 'english',
                                 lowercase = True,
                                 max_df = 0.5, #May want to tweak these last two
                                 min_df = 10)
        self.prior = [0,0] # positive, negative                            # Initialize Prior
        self.likelihood = [{},{}] # positive, negative                     # Initialize Liklihood

    # this function is only for classifying positive and negative sentiment.
    def fit(self,X,Y):
        for j in range(1000,X.shape[0]+1,1000):
          x = self.vectorizer.fit_transform(X[j-1000:j])
          x = np.array(x.toarray())
          positive_values = np.where(Y[j-1000:j] == 1, 1, 0)                # Convert Positive Values == 1
          negative_values = np.where(Y[j-1000:j] == 0, 1, 0)                # Convert Negative Values == 1
          self.prior[0] += (sum(positive_values)/x.shape[0])
          self.prior[1] += ((x.shape[0]-sum(positive_values))/x.shape[0])
          keys_to_pos = self.vectorizer.vocabulary_                         # Get dictionary (word : word position) in Tokenizer
          keys = keys_to_pos.keys()                                         # Get words in dictionary
          for key in keys:
              i = keys_to_pos[key]
              positive = sum(x[:,i].T * positive_values)
              negative = sum(x[:,i].T * negative_values)
              feature_name = key
              if feature_name not in self.likelihood[0]:
                self.likelihood[0][feature_name] = 0

              if feature_name not in self.likelihood[1]:
                self.likelihood[1][feature_name] = 0

              self.likelihood[0][feature_name] += positive
              self.likelihood[1][feature_name] += negative

        # laplace smoothing
        total_count = X.shape[0] + 2

        for key in self.likelihood[0].keys():                              # Find likelihood by determining if word is a positive or negative sentiment
            self.likelihood[0][key] += 1
            self.likelihood[1][key] += 1
            self.likelihood[0][key] /= total_count                         # Determine probablility for likelihoods
            self.likelihood[1][key] /= total_count

        self.prior[0] /= total_count                                       # Determine probablility for priors
        self.prior[1] /= total_count


#     # this function is only for classifying positive and negative sentiment.
#     def fit(self,X,Y):
#         x = self.vectorizer.fit_transform(X)
#         x = np.array(x.toarray())
#         positive_values = np.where(Y == 1, 1, 0)
#         negative_values = np.where(Y == 0, 1, 0)
#         self.prior.append(sum(positive_values)/x.shape[0])
#         self.prior.append((x.shape[0]-sum(positive_values))/x.shape[0])
#         for i in range(x.shape[1]):
#             # adding laplace smoothing
#             total_count = sum(x[:,i].T)
#             positive = sum(x[:,i].T * positive_values)
#             negative = sum(x[:,i].T * negative_values)
#             feature_name = self.vectorizer.get_feature_names()[i]
#             if positive > 0:
#                 self.likelihood[0][feature_name] = positive/total_count
#             if negative > 0:
#                 self.likelihood[1][feature_name] = negative/total_count

    def predict(self,X):
        predictions = []
        for j in range(1000, X.shape[0]+1, 1000):
            x = self.vectorizer.fit_transform(X[j-1000:j])
            x = np.array(x.toarray())
            keys_to_pos = self.vectorizer.vocabulary_
            keys = keys_to_pos.keys()
            for i in range(x.shape[0]):

                positive_prediction = self.prior[0]
                for key in keys:
                    j = keys_to_pos[key]
                    if x[i,j] != 0 and key in self.likelihood[0]:
                        positive_prediction *= self.likelihood[0][key] * x[i,j]

                negative_prediction = self.prior[1]
                for key in keys:
                    j = keys_to_pos[key]
                    if x[i,j] != 0 and key in self.likelihood[1]:
                        negative_prediction *= self.likelihood[1][key] * x[i,j]

                if positive_prediction >= negative_prediction:
                    predictions.append(1)
                else:
                    predictions.append(0)

        return np.array(predictions)

    def evaluate_accuracy(self, true_y, pred_y):
        return sum(np.where(true_y == pred_y,1,0))/ true_y.shape[0]
```

## Exporting attention weights · cell 35

```python
import csv
def write_attention(filename, tensor):
    # Open the CSV file for writing
    with open(f"/kaggle/working/{filename}", 'w', newline='') as csvfile:
        # Create a CSV writer object
        writer = csv.writer(csvfile)

        # Write each row of the tensor as a separate row in the CSV file
        for row in tensor:
            writer.writerow(row.tolist())
```

## Multilayer perceptron · cell 72

```python
class LinearLayer():
    def __init__(self,x_size, y_size, reg=None, reg_strength=0.01):
        self.w = np.random.normal(0 , 0.001, size = (y_size, x_size))
        self.b = np.random.normal(0 , 0.001, size = (y_size,1))
        self.dw = None
        self.db = None
        self.reg = reg
        self.reg_strength = reg_strength
        self.input = None

    def forward(self, x):
        self.input = x
        return (self.w @ x.T + self.b).T

    def backward(self, gradient):
        self.dw = (self.input.T @ gradient).T
        self.db = np.sum(gradient)

        # Regularization
        if self.reg == "L1":
            self.dw += self.reg_strength * np.abs(self.w)
        elif self.reg == "L2":
            self.dw += self.reg_strength * np.square(self.w)

        return gradient.dot(self.w)


class ReLULayer():
    def __init__(self):
        self.gradient = None

    def forward(self, x):
        self.gradient = np.where(x > 0, 1.0, 0.0)
        return  np.maximum(0, x)

    def backward(self, gradient):
        return gradient * self.gradient


class LeakyReLULayer():
    def __init__(self, alpha=0.01):
        self.alpha = alpha
        self.gradient = None

    def forward(self, x):
        self.gradient = np.where(x > 0, 1.0, self.alpha)
        return  np.where(x > 0, x, x * self.alpha)

    def backward(self, gradient):
        return gradient * self.gradient

class TanHLayer():
    def __init__(self):
        self.gradient = None

    def forward(self, x):
        self.gradient = 1 - np.tanh(x)**2
        return np.tanh(df)

    def backward(self, gradient):
        return gradient * self.gradient


class SoftmaxLayer():
    def __init__(self):
        self.probabilities = None

    def forward(self, x):
        exps = np.exp(x)
        probs = exps / np.sum(exps, axis=-1)[:, None]
        self.probabilities = probs
        return probs

    def backward(self, target):
        return self.probabilities - target


def activation_func(f):
        if f == "Relu":
            return ReLULayer()
        elif f == "LeakyReLU":
            return LeakyReLULayer()
        elif f == "Tanh":
            return TanHLayer()

class MLP:
    def __init__(self, functions, layer_units, learning_rate, reg=None, reg_strength=0.01):
        self.layers = []
        self.learning_rate = learning_rate
        if len(layer_units) != 0:
            self.layers.append(LinearLayer(input_layer_len, layer_units[0],reg, reg_strength))
            self.layers.append(activation_func(functions[0]))
            for i in range(0,len(layer_units)-1):
                self.layers.append(LinearLayer(layer_units[i], layer_units[i+1],reg, reg_strength))
                self.layers.append(activation_func(functions[i+1]))
            self.layers.append(LinearLayer(layer_units[-1], 2 ,reg, reg_strength))
            self.layers.append(SoftmaxLayer())

        self.loss_array = []
        self.accuracy_array = []

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, target):
        for layer in self.layers[::-1]:
            target = layer.backward(target)


    def fit(self, data_x, data_y, iterations):
        labels = np.eye(2)[np.array(data_y)]
        x = np.split(data_x, 200)
        y = np.split(labels, 200)
        n = 0
        opt = GradientDescentOptimizer(self)
        for i in tqdm(range(iterations)):
            predictions = self.forward(x[n])
            loss = -(y[n] * np.log(predictions)).sum(axis=-1).mean()
            self.loss_array.append(loss)
            self.backward(y[n])
            opt.update()

            n=n+1
            if n == 200:
                n = 0

    def predict(self,data_x):
        predictions = self.forward(data_x)
        return np.argmax(predictions, axis = 1)


class GradientDescentOptimizer:
    def __init__(self, mlp):
        self.mlp = mlp

    def update(self):
        for i in range(len(self.mlp.layers)-2,-1,-2):
            self.mlp.layers[i].b -= self.mlp.learning_rate * self.mlp.layers[i].db
            self.mlp.layers[i].w -= self.mlp.learning_rate * self.mlp.layers[i].dw
```

# Building a Neural Network from Scratch

Yeah, I built a neural network using just NumPy. No TensorFlow, no PyTorch - just math and Python.

## What is this?

This is a simple feedforward neural network that actually works. I made it to understand what's really happening under the hood of all those fancy ML frameworks. Turns out, it's not that complicated once you break it down.

The network can solve XOR problems, separate circles, and even handle spiral patterns. Pretty cool for ~300 lines of code.

## How it works

The network has three layers:
- Input: 2 neurons (x and y coordinates)
- Hidden: 8 neurons with ReLU
- Output: 1 neuron with sigmoid

### Forward pass
You multiply stuff, add bias, apply activation. Repeat for each layer.

```python
z1 = X @ W1 + b1
a1 = relu(z1)
z2 = a1 @ W2 + b2
a2 = sigmoid(z2)
```

### Backward pass
Calculate how wrong you were, then work backwards to figure out how to fix the weights. This is where the magic happens.

```python
error = predictions - actual
# propagate error backwards
# update weights
weights = weights - learning_rate * gradient
```

That's gradient descent in a nutshell.

## Example usage

```python
from neural_network import NeuralNetwork

# make some data
X, Y = generate_circular_data(300)

# create network
nn = NeuralNetwork(input_size=2, hidden_size=8, output_size=1, learning_rate=0.5)

# train it
nn.train(X, Y, epochs=1000)

# check how it did
predictions = nn.predict(X)
```

## The datasets

**XOR** - The classic. Can't solve this with a single layer. Needs that hidden layer to work.

**Circular** - Points inside/outside a circle. Good for seeing how the network creates curved boundaries.

**Spiral** - Two spirals wrapped around each other. Actually pretty hard. If your network can handle this, it's working well.

## Things to play with

The fun part is tweaking stuff to see what happens:

- `learning_rate`: Start with 0.1-0.5. Too high and it goes crazy. Too low and it takes forever.
- `hidden_size`: More neurons = more capacity. But also slower and might overfit.
- `epochs`: How many times to loop through the data. Usually 1000-3000 is good.

If loss goes to NaN, your learning rate is too high. If it's not learning, try more epochs or adjust the learning rate.

## Project structure

```
Task 1.ipynb    # main notebook, everything's here
README.md       # you're reading it
```

I kept it simple on purpose. One notebook, everything in order. Easy to follow.

## What I learned

Building this taught me more about neural networks than any tutorial. You really understand backpropagation when you implement it yourself.

Some gotchas I ran into:
- Weight initialization matters. Random isn't always good.
- Activation functions need to be carefully chosen
- Learning rate is stupidly important
- Sometimes it just doesn't converge and you need to restart with different initial weights

## The math (if you care)

Forward propagation:
```
z = Wx + b
a = activation(z)
```

Backpropagation uses chain rule:
```
dL/dW = dL/da * da/dz * dz/dW
```

Then update:
```
W_new = W_old - α * dL/dW
```

Where α is learning rate.

## Results I got

- XOR: 100% accuracy in about 2000 epochs
- Circular: ~98% accuracy in 1000 epochs  
- Spiral: ~95% accuracy in 3000 epochs (this one's tough)

## If something breaks

**"No module named numpy"** → `pip install numpy`

**Loss is NaN** → Learning rate too high, try 0.1 or lower

**Not learning** → Increase epochs or adjust learning rate

**No plots showing** → Add `%matplotlib inline` at the top

## Contributing

Found a bug? Have an idea? Pull requests welcome. I'm especially interested in:
- Better visualization ideas
- More interesting datasets
- Performance improvements
- Different optimizers (Adam would be cool)

Just fork it, make your changes, and send a PR.

## Why I made this

Honestly? I was tired of using black box libraries without understanding what they do. This project forced me to learn the fundamentals. Now when I use PyTorch or TensorFlow, I actually know what's happening.

If you're learning ML, I really recommend doing this yourself. Copy the math, implement it, break it, fix it. You'll learn way more than following tutorials.

## Resources that helped

- Michael Nielsen's book "Neural Networks and Deep Learning" (free online)
- 3Blue1Brown's neural network videos (best visual explanations)
- Andrew Ng's ML course (classic for a reason)
- Just... lots of debugging and StackOverflow

## License

MIT. Use it however you want. Would be cool if you let me know if you build something with it though.

## Contact

Questions? Improvements? Just want to chat about neural networks?

- GitHub: [@ChohraGafarova](https://github.com/ChohraGafarova)
- Email: cohre.qafarova@gmail.com

Built this over a weekend. Hope it helps someone else learn too.

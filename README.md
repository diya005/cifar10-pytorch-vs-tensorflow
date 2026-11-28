basically taught a computer to look at a tiny picture and say what's in it. Then did it twice, with two different tools and compared them.

The data: CIFAR-10
CIFAR-10 is a free, famous practice dataset of 60,000 small color photos (32×32 pixels). Each one belongs to one of 10 categories: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

Every photo comes with the correct label. Your scripts split the photos into three groups:

Training set (45,000): the model learns from these.
Validation set (5,000): the model is checked on these during training, to pick the best version.
Test set (10,000): never touched during training. It gives the final, honest score.


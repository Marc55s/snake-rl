// rust-playground
// Deep Q-Network (DQN) implementation for Snake Game in Rust.
// This is a complete, self-contained implementation including the game, a simplified
// Neural Network, and the training loop.
//
// NOTE: This code uses basic Rust features for matrix operations and relies on a custom,
// minimal implementation of a Neural Network's forward pass and training loop, as
// external deep learning crates (like tch or tensorflow) are not available here.

use std::collections::VecDeque;
use rand::Rng;

mod simulation;
use crate::simulation::Game;


// --- 2. NEURAL NETWORK (SIMPLIFIED DQN) ---

// --- 2.1 NN Utility Functions ---

// Simple sigmoid activation function
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// Derivative of sigmoid
fn sigmoid_derivative(y: f32) -> f32 {
    y * (1.0 - y)
}

// --- 2.2 Neural Network Definition ---

struct NeuralNetwork {
    // Weights and biases are stored as flat vectors for simplicity,
    // though in a real NN library they would be matrices/tensors.
    // Here we use two layers: Input -> Hidden -> Output
    weights1: Vec<f32>, // (HIDDEN_SIZE x INPUT_SIZE)
    biases1: Vec<f32>,  // (HIDDEN_SIZE)
    weights2: Vec<f32>, // (OUTPUT_SIZE x HIDDEN_SIZE)
    biases2: Vec<f32>,  // (OUTPUT_SIZE)

    input_size: usize,
    hidden_size: usize,
    output_size: usize,
}

impl NeuralNetwork {
    fn new(input_size: usize, hidden_size: usize, output_size: usize) -> Self {
        let mut rng = rand::rng();

        // Initialize weights randomly between -0.5 and 0.5
        let mut init_weight = |size: usize| -> Vec<f32> {
            (0..size).map(|_| rng.random_range(-0.5..0.5)).collect()
        };

        NeuralNetwork {
            weights1: init_weight(hidden_size * input_size),
            biases1: init_weight(hidden_size),
            weights2: init_weight(output_size * hidden_size),
            biases2: init_weight(output_size),
            input_size,
            hidden_size,
            output_size,
        }
    }

    // Forward pass: Calculates Q-values for a given state (input)
    fn forward(&self, input: &[f32]) -> Vec<f32> {
        // Hidden Layer Calculation
        let mut hidden_output = vec![0.0; self.hidden_size];
        for i in 0..self.hidden_size {
            let mut sum = 0.0;
            for j in 0..self.input_size {
                // weights1[i * input_size + j] is W_ij from input j to hidden i
                sum += input[j] * self.weights1[i * self.input_size + j];
            }
            hidden_output[i] = sigmoid(sum + self.biases1[i]);
        }

        // Output Layer Calculation (Q-values)
        let mut output = vec![0.0; self.output_size];
        for i in 0..self.output_size {
            let mut sum = 0.0;
            for j in 0..self.hidden_size {
                // weights2[i * hidden_size + j] is W_ij from hidden j to output i
                sum += hidden_output[j] * self.weights2[i * self.hidden_size + j];
            }
            output[i] = sum + self.biases2[i]; // No activation on output layer (regression for Q-values)
        }
        output
    }
    
    // --- 2.3 Training (Simplified Backpropagation) ---
    // This is a simplified manual implementation of backpropagation for one transition
    // A real DQN uses batches and more advanced optimizers.
    fn train(&mut self, state: &[f32], target_q_values: &[f32], learning_rate: f32) {
        // 1. Forward Pass to get activation values
        let mut hidden_sums = vec![0.0; self.hidden_size];
        let mut hidden_output = vec![0.0; self.hidden_size];
        let mut output_sums = vec![0.0; self.output_size];
        let mut output = vec![0.0; self.output_size];

        // Hidden Pass (Store sums for derivative calculation)
        for i in 0..self.hidden_size {
            let mut sum = 0.0;
            for j in 0..self.input_size {
                sum += state[j] * self.weights1[i * self.input_size + j];
            }
            hidden_sums[i] = sum + self.biases1[i];
            hidden_output[i] = sigmoid(hidden_sums[i]);
        }

        // Output Pass
        for i in 0..self.output_size {
            let mut sum = 0.0;
            for j in 0..self.hidden_size {
                sum += hidden_output[j] * self.weights2[i * self.hidden_size + j];
            }
            output_sums[i] = sum + self.biases2[i];
            output[i] = output_sums[i]; // Linear output
        }

        // 2. Backpropagation
        
        // Output Layer Error (No activation, so derivative is 1)
        let mut output_error = vec![0.0; self.output_size];
        for i in 0..self.output_size {
            output_error[i] = target_q_values[i] - output[i];
        }

        // Hidden Layer Error (uses derivative of sigmoid)
        let mut hidden_error = vec![0.0; self.hidden_size];
        for i in 0..self.hidden_size {
            let mut sum = 0.0;
            for j in 0..self.output_size {
                sum += output_error[j] * self.weights2[j * self.hidden_size + i];
            }
            // Chain rule: error * derivative of activation (sigmoid_derivative(hidden_output[i]))
            hidden_error[i] = sum * sigmoid_derivative(hidden_output[i]);
        }

        // 3. Update Weights and Biases (Output Layer)
        for i in 0..self.output_size {
            // Update Weights
            for j in 0..self.hidden_size {
                let index = i * self.hidden_size + j;
                self.weights2[index] += learning_rate * output_error[i] * hidden_output[j];
            }
            // Update Biases
            self.biases2[i] += learning_rate * output_error[i];
        }

        // 4. Update Weights and Biases (Hidden Layer)
        for i in 0..self.hidden_size {
            // Update Weights
            for j in 0..self.input_size {
                let index = i * self.input_size + j;
                self.weights1[index] += learning_rate * hidden_error[i] * state[j];
            }
            // Update Biases
            self.biases1[i] += learning_rate * hidden_error[i];
        }
    }
}

// --- 3. REPLAY BUFFER (EXPERIENCE REPLAY) ---

// A single training step transition
#[derive(Clone)]
struct Transition {
    state: Vec<f32>,
    action: u8,
    reward: f32,
    next_state: Vec<f32>,
    done: bool,
}

struct ReplayBuffer {
    buffer: VecDeque<Transition>,
    capacity: usize,
}

impl ReplayBuffer {
    fn new(capacity: usize) -> Self {
        ReplayBuffer {
            buffer: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    fn push(&mut self, transition: Transition) {
        if self.buffer.len() == self.capacity {
            self.buffer.pop_front();
        }
        self.buffer.push_back(transition);
    }

    fn sample(&self, batch_size: usize) -> Vec<Transition> {
        let mut rng = rand::rng();
        let buffer_size = self.buffer.len();
        if buffer_size < batch_size {
            return Vec::new(); // Not enough samples
        }

        let indices: Vec<usize> = (0..batch_size)
            .map(|_| rng.random_range(0..buffer_size))
            .collect();

        indices.into_iter().map(|i| self.buffer[i].clone()).collect()
    }
}


// --- 4. DQN AGENT & TRAINING LOOP ---

struct DQNAgent {
    game: Game,
    q_network: NeuralNetwork,
    target_network: NeuralNetwork,
    buffer: ReplayBuffer,
    // Hyperparameters
    gamma: f32, // Discount Factor
    alpha: f32, // Learning Rate
    epsilon: f32, // Exploration Rate
    epsilon_decay: f32,
    epsilon_min: f32,
    batch_size: usize,
}

impl DQNAgent {
    fn new(width: i32, height: i32) -> Self {
        const INPUT_SIZE: usize = 11; // Danger(3) + Direction(4) + Food(4)
        const HIDDEN_SIZE: usize = 256;
        const OUTPUT_SIZE: usize = 3; // 0: Straight, 1: Right, 2: Left

        let q_network = NeuralNetwork::new(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE);
        let target_network = NeuralNetwork::new(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE);

        DQNAgent {
            game: Game::new(width, height),
            q_network,
            target_network,
            buffer: ReplayBuffer::new(10_000), // Max capacity of 10k experiences
            gamma: 0.9,
            alpha: 0.001,
            epsilon: 1.0,
            epsilon_decay: 0.9995,
            epsilon_min: 0.01,
            batch_size: 64,
        }
    }

    // Epsilon-Greedy action selection
    fn choose_action(&mut self, state: &[f32]) -> u8 {
        let mut rng = rand::rng();
        if rng.random::<f32>() < self.epsilon {
            // Exploration: Choose a random action (0, 1, or 2)
            rng.random_range(0..3)
        } else {
            // Exploitation: Choose the best action based on Q-Network
            let q_values = self.q_network.forward(state);
            // np.argmax is equivalent to finding the index of the max value
            q_values.iter().enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .map(|(index, _)| index as u8)
                .unwrap_or(0) // Default to straight
        }
    }

    // Training step using a batch of transitions
    fn experience_replay(&mut self) {
        let batch = self.buffer.sample(self.batch_size);
        if batch.is_empty() { return; }

        for transition in batch {
            // 1. Get Q-values for the next state (s') using the Target Network
            let next_q_values = self.target_network.forward(&transition.next_state);
            let max_next_q = next_q_values.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));

            // 2. Calculate the Target Q-value (R + gamma * max_Q(s', a'))
            let target_q = if transition.done {
                transition.reward // Only the immediate reward if the episode ended
            } else {
                transition.reward + self.gamma * max_next_q
            };

            // 3. Get Q-values for the current state (s) using the Q-Network
            let mut current_q_values = self.q_network.forward(&transition.state);

            // 4. Update the specific action's Q-value to be the target
            current_q_values[transition.action as usize] = target_q;

            // 5. Train the Q-Network to match the target Q-values
            self.q_network.train(
                &transition.state,
                &current_q_values,
                self.alpha,
            );
        }
    }

    fn train_agent(&mut self, num_episodes: u32) {
        let mut total_score = 0;
        let mut max_score = 0;
        let mut target_update_counter = 0;
        let target_update_freq = 100;

        println!("--- Starting DQN Training for Snake ---");
        println!("Episodes: {}, Grid: {}x{}, Initial Epsilon: {}", num_episodes, self.game.width, self.game.height, self.epsilon);

        for episode in 1..=num_episodes {
            self.game = Game::new(self.game.width, self.game.height);
            let mut state = self.game.get_state();
            let mut done = false;

            while !done {
                let action = self.choose_action(&state);
                let (next_state, reward, is_done) = self.game.step(action);

                let transition = Transition {
                    state: state.clone(),
                    action,
                    reward,
                    next_state: next_state.clone(),
                    done: is_done,
                };

                // Store transition in the replay buffer
                self.buffer.push(transition);

                state = next_state;
                done = is_done;

                // Train the network
                self.experience_replay();

                // Decay epsilon (less exploration over time)
                self.epsilon = f32::max(self.epsilon_min, self.epsilon * self.epsilon_decay);
            }

            // End of episode stats
            total_score += self.game.score;
            max_score = u32::max(max_score, self.game.score);

            if episode % 100 == 0 {
                let avg_score = total_score as f32 / 100.0;
                println!("Episode: {:<5} | Avg Score (100 runs): {:.2} | Max Score: {} | Epsilon: {:.4}",
                         episode, avg_score, max_score, self.epsilon);
                total_score = 0;
                max_score = 0;
            }

            // Update the Target Network (soft copy the weights from the Q-Network)
            target_update_counter += 1;
            if target_update_counter >= target_update_freq {
                self.target_network.weights1.copy_from_slice(&self.q_network.weights1);
                self.target_network.biases1.copy_from_slice(&self.q_network.biases1);
                self.target_network.weights2.copy_from_slice(&self.q_network.weights2);
                self.target_network.biases2.copy_from_slice(&self.q_network.biases2);
                target_update_counter = 0;
            }
        }
    }
}

// --- 5. MAIN EXECUTION ---

fn main() {
    // Note: Due to the complexity of the neural network math implemented from scratch,
    // the training process here is conceptual and primarily demonstrates the DQN structure.
    // A real-world application would use a high-performance deep learning library (like PyTorch/TensorFlow).

    let mut agent = DQNAgent::new(6, 6); // 10x10 grid
    agent.train_agent(500); // Train for 5,000 episodes
}

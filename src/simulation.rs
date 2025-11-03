use std::collections::VecDeque;
use rand::Rng;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Direction {
    Up,
    Down,
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

#[derive(Debug)]
pub struct Game {
    pub width: i32,
    pub height: i32,
    pub snake: VecDeque<Point>,
    pub direction: Direction,
    pub food: Point,
    pub score: u32,
    pub game_over: bool,
}

// --- 1.2 Game Implementation ---

impl Game {
    pub fn new(width: i32, height: i32) -> Self {
        let start_pos = Point { x: width / 2, y: height / 2 };
        let mut snake = VecDeque::new();
        snake.push_front(start_pos);

        let mut game = Game {
            width,
            height,
            snake,
            direction: Direction::Right,
            food: Point { x: 0, y: 0 },
            score: 0,
            game_over: false,
        };

        game.spawn_food();
        game
    }

    pub fn spawn_food(&mut self) {
        let mut rng = rand::rng();
        loop {
            let x = rng.random_range(0..self.width);
            let y = rng.random_range(0..self.height);
            let new_food = Point { x, y };

            // Ensure food doesn't spawn on the snake
            if !self.snake.contains(&new_food) {
                self.food = new_food;
                break;
            }
        }
    }

    // Returns: (next_state, reward, done)
    pub fn step(&mut self, action: u8) -> (Vec<f32>, f32, bool) {
        let _old_direction = self.direction;

        // 0: Straight, 1: Right, 2: Left
        match action {
            1 => self.direction = self.turn_right(),
            2 => self.direction = self.turn_left(),
            _ => { /* Go straight (action 0) - direction remains old_direction */ }
        }

        let head = self.snake.front().unwrap().clone();
        let mut new_head = head;

        match self.direction {
            Direction::Up    => new_head.y -= 1,
            Direction::Down  => new_head.y += 1,
            Direction::Left  => new_head.x -= 1,
            Direction::Right => new_head.x += 1,
        }

        let mut reward = -0.1; // Small negative reward for survival (encourages efficiency)
        self.game_over = false;

        // Check for collision with walls or self
        if new_head.x < 0 || new_head.x >= self.width ||
           new_head.y < 0 || new_head.y >= self.height ||
           self.snake.contains(&new_head)
        {
            self.game_over = true;
            reward = -10.0; // Large penalty for death
        }

        if !self.game_over {
            self.snake.push_front(new_head);

            // Check for eating food
            if new_head == self.food {
                reward = 10.0; // Large positive reward for eating
                self.score += 1;
                self.spawn_food();
            } else {
                // If no food, remove tail (snake moves)
                self.snake.pop_back();
            }
        }

        let state = self.get_state();
        (state, reward, self.game_over)
    }

    // Helper functions for turning
    pub fn turn_right(&self) -> Direction {
        match self.direction {
            Direction::Up    => Direction::Right,
            Direction::Right => Direction::Down,
            Direction::Down  => Direction::Left,
            Direction::Left  => Direction::Up,
        }
    }

    pub fn turn_left(&self) -> Direction {
        match self.direction {
            Direction::Up    => Direction::Left,
            Direction::Left  => Direction::Down,
            Direction::Down  => Direction::Right,
            Direction::Right => Direction::Up,
        }
    }

    // --- 1.3 State Representation (Input for NN) ---
    // The state is an 11-element vector representing immediate danger and food direction.
    pub fn get_state(&self) -> Vec<f32> {
        let head = self.snake.front().unwrap();

        // The four possible directions relative to the current direction
        let dirs = [
            self.direction,
            self.turn_right(),
            self.turn_left(),
        ];

        // 1. DANGER (3 inputs: straight, right, left)
        // Check for collision if moving straight, right turn, or left turn
        let danger: Vec<f32> = dirs.iter().map(|&d| {
            let next_pos = match d {
                Direction::Up    => Point { x: head.x, y: head.y - 1 },
                Direction::Down  => Point { x: head.x, y: head.y + 1 },
                Direction::Left  => Point { x: head.x - 1, y: head.y },
                Direction::Right => Point { x: head.x + 1, y: head.y },
            };

            // Check boundary collision
            if next_pos.x < 0 || next_pos.x >= self.width ||
               next_pos.y < 0 || next_pos.y >= self.height
            {
                return 1.0;
            }
            // Check self-collision (ignoring the very first segment which is the head itself)
            if self.snake.len() > 1 && self.snake.iter().skip(1).any(|&p| p == next_pos) {
                 return 1.0;
            }
            0.0
        }).collect();

        // 2. SNAKE DIRECTION (4 inputs: Up, Down, Left, Right - one-hot encoded)
        let mut dir_oh = vec![0.0; 4];
        match self.direction {
            Direction::Up    => dir_oh[0] = 1.0,
            Direction::Down  => dir_oh[1] = 1.0,
            Direction::Left  => dir_oh[2] = 1.0,
            Direction::Right => dir_oh[3] = 1.0,
        }

        // 3. FOOD DIRECTION (4 inputs: Up, Down, Left, Right)
        let food_dir = vec![
            if self.food.y < head.y { 1.0 } else { 0.0 }, // Food Up
            if self.food.y > head.y { 1.0 } else { 0.0 }, // Food Down
            if self.food.x < head.x { 1.0 } else { 0.0 }, // Food Left
            if self.food.x > head.x { 1.0 } else { 0.0 }, // Food Right
        ];

        // Combined state vector: [Danger (3), Direction (4), Food Direction (4)] => 11 inputs
        let mut state = Vec::with_capacity(11);
        state.extend_from_slice(&danger);
        state.extend_from_slice(&dir_oh);
        state.extend_from_slice(&food_dir);
        state
    }
}

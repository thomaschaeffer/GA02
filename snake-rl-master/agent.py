from replay_buffer import ReplayBufferNumpy
import numpy as np
import pickle
import os

import torch
import torch.nn as nn
import torch.optim as optim




class Agent():
    """Base class for DeepQLearningAgent

    Attributes
    ----------
    _board_size : int
        Size of board, keep greater than 6 for useful learning
        should be the same as the env board size
    _n_frames : int
        Total frames to keep in history when making prediction
        should be the same as env board size
    _buffer_size : int
        Size of the buffer, how many examples to keep in memory
        should be large for DQN
    _n_actions : int
        Total actions available in the env, should be same as env
    _gamma : float
        Reward discounting to use for future rewards, useful in policy
        gradient, keep < 1 for convergence
    _use_target_net : bool
        If use a target network to calculate next state Q values,
        necessary to stabilise DQN learning
    _input_shape : tuple
        Tuple to store individual state shapes
    _board_grid : Numpy array
        A square filled with values from 0 to board size **2,
        Useful when converting between row, col and int representation
    _version : str
        model version string
    """
    def __init__(self, board_size=10, frames=2, buffer_size=10000,
                 gamma=0.99, n_actions=4, use_target_net=True,
                 version='v17.1'):
        """ initialize the agent

        Parameters
        ----------
        board_size : int, optional
            The env board size, keep > 6
        frames : int, optional
            The env frame count to keep old frames in state
        buffer_size : int, optional
            Size of the buffer, keep large for DQN
        gamma : float, optional
            Agent's discount factor, keep < 1 for convergence
        n_actions : int, optional
            Count of actions available in env
        use_target_net : bool, optional
            Whether to use target network, necessary for DQN convergence
        version : str, optional except NN based models
            path to the model architecture json
        """
        self._board_size = board_size
        self._n_frames = frames
        self._buffer_size = buffer_size
        self._n_actions = n_actions
        self._gamma = gamma
        self._use_target_net = use_target_net
        self._input_shape = (self._board_size, self._board_size, self._n_frames)
        # reset buffer also initializes the buffer
        self.reset_buffer()
        self._board_grid = np.arange(0, self._board_size**2)\
                             .reshape(self._board_size, -1)
        self._version = version

    def get_gamma(self):
        """Returns the agent's gamma value

        Returns
        -------
        _gamma : float
            Agent's gamma value
        """
        return self._gamma

    def reset_buffer(self, buffer_size=None):
        """Reset current buffer 
        
        Parameters
        ----------
        buffer_size : int, optional
            Initialize the buffer with buffer_size, if not supplied,
            use the original value
        """
        if(buffer_size is not None):
            self._buffer_size = buffer_size
        self._buffer = ReplayBufferNumpy(self._buffer_size, self._board_size, 
                                    self._n_frames, self._n_actions)

    def get_buffer_size(self):
        """Get the current buffer size
        
        Returns
        -------
        buffer size : int
            Current size of the buffer
        """
        return self._buffer.get_current_size()

    def add_to_buffer(self, board, action, reward, next_board, done, legal_moves):
        """Add current game step to the replay buffer

        Parameters
        ----------
        board : Numpy array
            Current state of the board, can contain multiple games
        action : Numpy array or int
            Action that was taken, can contain actions for multiple games
        reward : Numpy array or int
            Reward value(s) for the current action on current states
        next_board : Numpy array
            State obtained after executing action on current state
        done : Numpy array or int
            Binary indicator for game termination
        legal_moves : Numpy array
            Binary indicators for actions which are allowed at next states
        """
        self._buffer.add_to_buffer(board, action, reward, next_board, 
                                   done, legal_moves)

    def save_buffer(self, file_path='', iteration=None):
        """Save the buffer to disk

        Parameters
        ----------
        file_path : str, optional
            The location to save the buffer at
        iteration : int, optional
            Iteration number to tag the file name with, if None, iteration is 0
        """
        if(iteration is not None):
            assert isinstance(iteration, int), "iteration should be an integer"
        else:
            iteration = 0
        with open("{}/buffer_{:04d}".format(file_path, iteration), 'wb') as f:
            pickle.dump(self._buffer, f)

    def load_buffer(self, file_path='', iteration=None):
        """Load the buffer from disk
        
        Parameters
        ----------
        file_path : str, optional
            Disk location to fetch the buffer from
        iteration : int, optional
            Iteration number to use in case the file has been tagged
            with one, 0 if iteration is None

        Raises
        ------
        FileNotFoundError
            If the requested file could not be located on the disk
        """
        if(iteration is not None):
            assert isinstance(iteration, int), "iteration should be an integer"
        else:
            iteration = 0
        with open("{}/buffer_{:04d}".format(file_path, iteration), 'rb') as f:
            self._buffer = pickle.load(f)

    def _point_to_row_col(self, point):
        """Covert a point value to row, col value
        point value is the array index when it is flattened

        Parameters
        ----------
        point : int
            The point to convert

        Returns
        -------
        (row, col) : tuple
            Row and column values for the point
        """
        return (point//self._board_size, point%self._board_size)

    def _row_col_to_point(self, row, col):
        """Covert a (row, col) to value
        point value is the array index when it is flattened

        Parameters
        ----------
        row : int
            The row number in array
        col : int
            The column number in array
        Returns
        -------
        point : int
            point value corresponding to the row and col values
        """
        return row*self._board_size + col

class DeepQ_CNN_V17_1(nn.Module):
    #CNN Architecture based on the model config V17.1

    def __init__(self, board_size, n_frames, n_actions):
        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(n_frames,16, kernel_size =3, padding=1),
            nn.ReLU(),

            nn.Conv2d(16,32,kernel_size=3),
            nn.ReLU(),

            nn.Conv2d(32,64,kernel_size=5),
            nn.ReLU()

        )

        with torch.no_grad():
            dummy = torch.zeros(1,n_frames,board_size, board_size)
            size= self.conv(dummy).view(1,-1).size(1)
        
        self.fc = nn.Sequential(
            nn.Linear(size,64),
            nn.ReLU(),
            nn.Linear(64,n_actions)
        )

    def forward(self, x):
        x =self.conv(x)
        x = x.reshape(x.size(0),-1)
        return self.fc(x)



class DeepQLearningAgent(Agent):

    def __init__(self, board_size=10, frames=4, buffer_size=10000,
                 gamma=0.99, n_actions=4, use_target_net=True,
                 version='v17.1'):
        super().__init__(board_size, frames, buffer_size,gamma, n_actions, use_target_net,version)

        #select cpu or gpu
        self.device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
        #smooth l1 (huber) loss
        self._loss_fn=nn.SmoothL1Loss()

        self._model = None
        self._target_net = None
        self._optimizer=None

        self.reset_models()

    def reset_models(self):
        #we create a new model and optimizer
        self._model=self._agent_model().to(self.device)
        self._optimizer= optim.RMSprop(self._model.parameters(), lr=0.0005)
        
        #we create a new target network
        if self._use_target_net :
            self._target_net = self._agent_model().to(self.device)
            self.update_target_net()

    def _prepare_input(self, board):
        
        #we had batch dimension if we need
        if board.ndim == 3 :
            board = board.reshape((1,) + self._input_shape)
       
        #normalize
        board = board.astype(np.float32)/ 4.0
        
        #we convert from TF to Pytorch
        board=board.transpose(0,3,1,2)
        return board

    def _get_model_outputs(self, board, model=None):

        #we prepare the input
        board = self._prepare_input(board)
        tensor=torch.from_numpy(board).to(self.device)

        
        #we choose the network
        if model is None:
            net = self._model
        elif model is self._target_net or model == 'target':
            net = self._target_net
        else:
            net = model
        
        net.eval()

        #we predict the q values
        with torch.no_grad():
            out=net(tensor)
        return out.cpu().numpy()


    def move(self, board, legal_moves, value=None):

        # use the agent model to make the predictions
        actions_values=self._get_model_outputs(board)
        masked_actions=np.where(legal_moves==1, actions_values, -np.inf)

        return np.argmax(masked_actions, axis=1)
    
    def _agent_model(self):
        #we create the CNN model
        return DeepQ_CNN_V17_1(self._board_size, self._n_frames, self._n_actions)


    def save_model(self, file_path='', iteration=0):
        #save the model
        os.makedirs(file_path, exist_ok=True)
        torch.save(self._model.state_dict(),"{}/model_{:04d}.pth".format(file_path,iteration))
        if self._use_target_net:
            torch.save(self._target_net.state_dict(), "{}/model_{:04d}_target.pth".format(file_path, iteration))


    def load_model(self, file_path='', iteration=0):
        #load the model
        self._model.load_state_dict(torch.load("{}/model_{:04d}.pth".format(file_path, iteration), map_location=self.device))
        if self._use_target_net:
            self._target_net.load_state_dict(torch.load("{}/model_{:04d}_target.pth".format(file_path, iteration), map_location=self.device))
            
    def train_agent(self, batch_size=32, num_games=1, reward_clip=False):
        state,action,reward,next_state,done,legals_moves=self._buffer.sample(batch_size)

        #reward clipping so -,0 or +1
        if reward_clip:
            reward=np.sign(reward)

        #calcul next Q values
        next_action_values = self._get_model_outputs(next_state, model='target')
        next_max=np.max(np.where(legals_moves==1,next_action_values,-np.inf), axis=1).reshape(-1,1)

        #calcul target value
        discounted=reward+self._gamma*next_max*(1-done)
        action_values_now=self._get_model_outputs(state, model=self._model)

        #update the action we choose
        if action.ndim > 1:
            action_idx=np.argmax(action,axis=1)
        else:
            action_idx=action.astype(int)
        #calculate the target
        target = action_values_now.copy()
        target[np.arange(batch_size),action_idx]=discounted.reshape(-1)
        
        #convert to tensor
        state_tensor=torch.from_numpy(self._prepare_input(state)).to(self.device)
        target_value=torch.from_numpy(target.astype(np.float32)).to(self.device)

        #train the model
        self._model.train()
        pred=self._model(state_tensor)
        loss=self._loss_fn(pred,target_value)
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()

        return float(loss.item())


    def update_target_net(self):
        #we copy weight into the target network
        if self._use_target_net:
            self._target_net.load_state_dict(self._model.state_dict())

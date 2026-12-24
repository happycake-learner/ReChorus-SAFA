# -*- coding: UTF-8 -*-
# @Author  : Chenyang Wang
# @Email   : THUwangcy@gmail.com

""" GRU4Rec
Reference:
	"Session-based Recommendations with Recurrent Neural Networks"
	Hidasi et al., ICLR'2016.
CMD example:
	python main.py --model_name GRU4Rec --emb_size 64 --hidden_size 128 --lr 1e-3 --l2 1e-4 --history_max 20 \
	--dataset 'Grocery_and_Gourmet_Food'
"""

import torch
import torch.nn as nn

from models.BaseModel import SequentialModel
from models.BaseImpressionModel import ImpressionSeqModel
from utils.entmax_and_losses import compute_full_catalog_loss

class GRU4RecBase(object):
	@staticmethod
	def parse_model_args(parser):
		parser.add_argument('--emb_size', type=int, default=64,
							help='Size of embedding vectors.')
		parser.add_argument('--hidden_size', type=int, default=64,
							help='Size of hidden vectors in GRU.')
		parser.add_argument('--loss_type', type=str, default='bpr',
							help='Training loss type: bpr, ce, or focal.')
		parser.add_argument('--focal_tau', type=float, default=6.0,
							help='Focusing parameter tau when loss_type=focal.')
		return parser

	def _base_init(self, args, corpus):
		self.emb_size = args.emb_size
		self.hidden_size = args.hidden_size
		self.loss_type = getattr(args, 'loss_type', 'bpr')
		self.focal_tau = getattr(args, 'focal_tau', 6.0)
		self._base_define_params()
		self.apply(self.init_weights)
	
	def _base_define_params(self):	
		self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)
		self.rnn = nn.GRU(input_size=self.emb_size, hidden_size=self.hidden_size, batch_first=True)
		# self.pred_embeddings = nn.Embedding(self.item_num, self.hidden_size)
		self.out = nn.Linear(self.hidden_size, self.emb_size)

	def forward(self, feed_dict):
		self.check_list = []
		i_ids = feed_dict['item_id']  # [batch_size, -1]
		history = feed_dict['history_items']  # [batch_size, history_max]
		lengths = feed_dict['lengths']  # [batch_size]

		his_vectors = self.i_embeddings(history)

		# Sort and Pack
		sort_his_lengths, sort_idx = torch.topk(lengths, k=len(lengths))
		sort_his_vectors = his_vectors.index_select(dim=0, index=sort_idx)
		history_packed = torch.nn.utils.rnn.pack_padded_sequence(
			sort_his_vectors, sort_his_lengths.cpu(), batch_first=True)

		# RNN
		output, hidden = self.rnn(history_packed, None)

		# Unsort
		unsort_idx = torch.topk(sort_idx, k=len(lengths), largest=False)[1]
		rnn_vector = hidden[-1].index_select(dim=0, index=unsort_idx)

		# Predicts
		# pred_vectors = self.pred_embeddings(i_ids)
		pred_vectors = self.i_embeddings(i_ids)
		rnn_vector = self.out(rnn_vector)
		prediction = (rnn_vector[:, None, :] * pred_vectors).sum(-1)
		
		u_v = rnn_vector.repeat(1,i_ids.shape[1]).view(i_ids.shape[0],i_ids.shape[1],-1)
		i_v = pred_vectors 
		
		target = feed_dict.get('target_item', None)
		if target is None and i_ids is not None:
			target = i_ids[:, 0]

		return {'prediction': prediction.view(feed_dict['batch_size'], -1),
				'u_v': u_v, 'i_v': i_v,
				'user_repr': rnn_vector,
				'target_item': target}

class GRU4Rec(SequentialModel, GRU4RecBase):
	reader = 'SeqReader'
	runner = 'BaseRunner'
	extra_log_args = ['emb_size', 'hidden_size', 'loss_type']

	@staticmethod
	def parse_model_args(parser):
		parser = GRU4RecBase.parse_model_args(parser)
		return SequentialModel.parse_model_args(parser)
	
	def __init__(self, args, corpus):
		SequentialModel.__init__(self, args, corpus)
		self._base_init(args, corpus)

	def forward(self, feed_dict):
		out_dict = GRU4RecBase.forward(self, feed_dict)
		return {
			'prediction': out_dict['prediction'],
			'user_repr': out_dict['user_repr'],
			'target_item': out_dict['target_item']
		}

	def loss(self, out_dict):
		if self.loss_type == 'bpr':
			return super().loss(out_dict)
		return compute_full_catalog_loss(
			out_dict['user_repr'], self.i_embeddings.weight,
			out_dict['target_item'], loss_type=self.loss_type, focal_tau=self.focal_tau
		)
	
class GRU4RecImpression(ImpressionSeqModel, GRU4RecBase):
	reader = 'ImpressionSeqReader'
	runner = 'ImpressionRunner'
	extra_log_args = ['emb_size', 'hidden_size']

	@staticmethod
	def parse_model_args(parser):
		parser = GRU4RecBase.parse_model_args(parser)
		return ImpressionSeqModel.parse_model_args(parser)
	
	def __init__(self, args, corpus):
		ImpressionSeqModel.__init__(self, args, corpus)
		self._base_init(args, corpus)

	def forward(self, feed_dict):
		return GRU4RecBase.forward(self, feed_dict)
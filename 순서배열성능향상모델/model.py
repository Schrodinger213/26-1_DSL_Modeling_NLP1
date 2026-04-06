import torch
import torch.nn.functional as F
from torch import nn

from module import Embedding, Relative_Position_Embedding, FusionTransformer

class FusionClassifier(nn.Module):
    def __init__(self, args):
        super(FusionClassifier, self).__init__()

        self.input_size = args.input_size
        self.hidden_size = args.hidden_size
        self.embed_dim = args.embed_dim
        # max_node_len = max_sent + max_rel + 1 (for robust pos encoding)
        self.max_node_len = args.max_sent_num + args.max_rel_num + 1
        self.dropout = nn.Dropout(args.dropout)

        self.rel_embedding = Embedding(
            vocab=args.rel_list,
            embed_dim=args.embed_dim
        )
        self.sent_proj = nn.Linear(self.input_size, self.hidden_size)
        self.rel_proj = nn.Linear(self.embed_dim, self.hidden_size)
        self.rel_pos_embedding = Relative_Position_Embedding(
            self.hidden_size, self.max_node_len * 2
        )
        self.fusion_transformer = FusionTransformer(
            {
                "num_layers": 1, "hidden_size": args.hidden_size,
                "num_heads": 8, "scaled": True
            }
        )
        
        # Regression head for a single coherence logit.
        self.fc = nn.Linear(self.hidden_size, self.hidden_size // 4)
        self.classifier = nn.Linear(args.hidden_size // 4, 1)
        
        self.classifier.weight.data.normal_(mean=0.0, std=0.02)
        self.classifier.bias.data.zero_()

    def forward(
        self,
        sent_vectors,
        sent_mask,
        rel_ids,
        pos_start,
        pos_end,
        sent_rel_mask,
        labels=None,
        flag="Train"
    ):
        # 1. Project sentence vectors
        if sent_vectors.dtype == torch.bfloat16:
            sent_vectors = sent_vectors.float()
        sent_vectors = self.dropout(sent_vectors)
        sent_vectors = self.sent_proj(sent_vectors)

        # 2. Embed and project relations
        rel_vectors = self.rel_embedding(rel_ids)
        rel_vectors = self.dropout(rel_vectors)
        rel_vectors = self.rel_proj(rel_vectors)

        # 3. Concatenate (Entities + Relations) -> Fusion Nodes
        input_vectors = torch.cat((sent_vectors, rel_vectors), dim=1)
        input_vectors = self.dropout(input_vectors)

        # 4. Positional Embedding
        rel_pos_vectors = self.rel_pos_embedding(pos_start, pos_end)

        # 5. Fusion Transformer Attention
        output, attn_weight = self.fusion_transformer(
            hidden_states=input_vectors,
            attention_mask=sent_mask,
            fusion_mask=sent_rel_mask,
            rel_pos_input=rel_pos_vectors
        )

        # 6. Top FC and Classifier
        output = self.dropout(output)
        output = self.fc(output)
        output = self.dropout(output)
        logits = self.classifier(output)

        # 7. Single Score output
        logits = logits.squeeze(-1)
        
        # Return the raw coherence logits together with attention weights.
        outputs = (logits, attn_weight)
        
        if flag.upper() == 'TRAIN' and labels is not None:
            loss_fct = nn.BCEWithLogitsLoss()
            loss = loss_fct(logits, labels.float())
            outputs = (loss,) + outputs

        return outputs

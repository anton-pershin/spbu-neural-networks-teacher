## Terminology

### General

| Term | Definition |
|------|------------|
| GetSomeMath | The course-content project hosted at `anton-pershin/getsomemath`, into which generated reports and figures are intended to be integrated. |
| Run directory | The Hydra-configured directory in which a pipeline writes its HTML report and all generated figures. |

### Reporting

| Term | Definition |
|------|------------|
| HTML report with LaTeX support | An HTML artifact that renders the pipeline's explanatory content and supports mathematical notation written in LaTeX. |
| Report model | The in-memory representation of a pipeline's output, containing HTML content, figure objects, artifact names, and optional figure captions. |
| Report builder | The pipeline-specific component that converts experiment results into a report model. |
| Report writer | The shared component that writes a report model's HTML and figures to the run directory and applies the SVG/PNG size-threshold rule. |

### Sequence modelling

| Term | Definition |
|------|------------|
| Token | One item in a modelled or tokenized sequence, such as a word, sentence-boundary marker, initial character, end-of-word marker, or string created by a merge. |
| Vocabulary | The finite set of tokens available to a model or tokenizer, including next-token choices in a language model or initial and learned tokens in BPE. |
| N-gram | A contiguous sequence of `n` tokens used by a count-based language model; the preceding `n - 1` tokens condition the next-token probability. |
| Language model | A model that assigns probabilities to token sequences or to a next token given its preceding tokens. |
| Perplexity | The exponential of the mean negative natural-log probability assigned to evaluation events; lower values indicate better probability assignment on the same evaluation contract. |
| Add-alpha smoothing | A probability estimate that adds the same positive alpha to every possible next-token count and normalizes each conditional distribution over the vocabulary. |
| Unknown token | The `<unk>` token that represents words excluded from the training vocabulary or unseen in training data. |
| Sentence-boundary token | A special token that marks sentence context or termination: `<bos>` supplies left context and `<eos>` is a predictable end event. |
| Byte-pair encoding (BPE) | A subword-tokenization algorithm that repeatedly replaces a selected adjacent token pair with a new token and records an ordered merge rule. This pipeline starts with character tokens. |
| Merge rule | An ordered adjacent token pair, its replacement token, and its learning rank. |
| End-of-word marker | The special token `</w>` appended to each word to preserve word boundaries during training and tokenization. |
| Training corpus | The configured ordered words and positive frequencies used to learn BPE merge rules. |
| Parallel corpus | An ordered collection of attributed sentence pairs in a source language and a target language, divided into training, validation, and test splits. |
| Machine translation | Automatic translation of text from a source language into a target language. |
| Encoder-decoder | A sequence model in which an encoder converts a source sequence into a representation used by a decoder to generate a target sequence. The M8 pipeline uses only the final encoder states. |
| Bidirectional GRU | Two gated recurrent units that read one sequence in opposite directions. A gated recurrent unit uses reset and update gates to control hidden-state changes. The M8 bridge joins only the final states from both directions. |
| Teacher forcing | A training procedure in which the decoder receives the reference target token at each step instead of its own previous prediction. |
| Greedy decoding | A free-running generation procedure that selects the highest-scoring permitted token at each step and feeds it to the next decoder step. |
| Training checkpoint | A model state and associated measurements at a configured epoch. M8 selects the state with the highest validation exact match, with validation loss and epoch as tie-breakers. |
| Translation exact match | The fraction of generated translations whose case-normalized word and punctuation tokens exactly equal the single reference in content, order, and count. |
| Dropout | A regularization operation that randomly zeroes activations during training and is disabled during evaluation. |

### Attention

| Term | Definition |
|------|------------|
| Token embedding | A learned vector representation of a token ID supplied to a neural sequence model. |
| Self-attention | An attention operation whose queries, keys, and values come from the same sequence. |
| Scaled dot-product self-attention | Self-attention whose logits are query-key dot products divided by the square root of the key dimension and normalized with softmax. |
| Query | A vector computed from one token position and compared with keys to determine where that position attends. |
| Key | A vector computed from one token position and compared with a query to determine an attention logit. |
| Value | A vector computed from one token position and included in the weighted sum that forms an attention output. |
| Attention weight | A nonnegative softmax-normalized scalar assigned to one query-key pair; weights for one query sum to one over available keys. |
| Attention head | The computation that produces output embeddings from queries, keys, values, and their attention weights. |
| Multi-head attention | Parallel attention heads whose outputs are combined by an output projection. |
| Causal mask | A rule that prevents a query position from attending to later key positions. |
| Attention-only transformer | A transformer composed of embedding, residual attention, and unembedding components without MLP blocks. |
| Previous-token head | An attention head that attends from each position to the immediately preceding position and writes previous-token information into the residual stream. |
| Induction head | An attention head that exhibits prefix matching and copying on repeated random sequences, thereby promoting `[A][B] ... [A] -> [B]`. |
| Prefix matching | Attention to a token that followed an earlier occurrence of the current token or recent tokens. |
| Copying | A head behavior whose output increases the logit of the token it attends to. |
| OV circuit | The direct linear token path through a head's value and output projections and the model unembedding; its diagonal measures copying in the self-attention pipeline. |
| Head ablation | Deliberate removal of a head's output. This pipeline zeros the output before the output projection and does not preserve downstream attention patterns. |
| Previous-token score | The mean attention from each measured query position to its immediately preceding key position. |
| Induction score | The mean attention from a repeated-sequence query to the token after the corresponding earlier copy. Four-copy evaluation sums this attention over all earlier canonical copies. |

### Recurrent networks

| Term | Definition |
|------|------------|
| Vanilla RNN | A recurrent neural network whose hidden state at each step is a shared affine transformation of the input and previous hidden state followed by one element-wise activation. This pipeline uses `tanh`. |
| Backpropagation through time (BPTT) | Reverse-mode automatic differentiation through the recurrent steps of an unrolled RNN. |
| Hidden-state adjoint | The derivative of the configured loss with respect to one separate hidden-state tensor in the unrolled recurrence. |
| Relative state-gradient norm | The L2 norm of a hidden-state adjoint at a configured lag divided by a reference-state adjoint norm for the same sequence, followed by the configured batch average. The BPTT audit uses the final state; the gradient-flow audit uses the last blank state before reproduction. |
| Relative cell-gradient norm | The L2 norm of an LSTM cell-state adjoint at a configured lag divided by the reference cell-state adjoint norm for the same sequence, followed by the configured batch average. |
| LSTM | A recurrent neural network with an additive internal cell state and input, forget, and output gates that control information flow between the cell and hidden states. |
| Cell-state adjoint | The derivative of the configured loss with respect to one separate LSTM cell-state tensor in the unrolled recurrence. |
| Direct cell-path contribution | The part of an earlier cell-state adjoint obtained by applying the intervening forget gates element-wise to the reference cell-state adjoint, without including hidden-state or other gate paths. |
| Mean forget-gate activation | At one time step, the scalar average of all forget-gate components over the configured batch and hidden dimensions. |
| Per-position loss | The mean cross-entropy at one reproduction position, evaluated separately from the other reproduction positions. |
| Copy memory task | A synthetic task in which a model receives random symbols, a delimiter, a blank gap, and reproduction positions; loss measures reproduction of the original symbols. |
| Blank gap | The sequence of blank inputs between the delimiter and the reproduction positions in the copy memory task. |
| Adding problem | A synthetic task in which two marked values in a random sequence must be summed at the final output. |
| Matched-weight float64 check | A repeated audit that converts the same float32 model and batch to float64 so numerical range effects can be separated from the recurrent gradient trend. |

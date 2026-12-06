# GPT-2 do zero em português

O [notebook](atividade_solucao_121210320.ipynb) adapta o GPT-2 de [Sebastian Raschka](guide/base-sebastian/) ao corpus da UFCG. Compara o feed-forward original com GELU à variante SwiGLU, de largura 682, com 688 parâmetros a menos.

## Executar no Colab

1. Coloque `corpus_ufcg_introducoes_alunos.zip` em **Meu Drive → Colab Notebooks**.
2. Abra o notebook, selecione uma GPU e clique em **Executar tudo**. Autorize o Drive.
3. Se a sessão cair, repita a execução. O notebook reutiliza o BPE, retoma treinos interrompidos e reabre rodadas concluídas.

O projeto fica em `Colab Notebooks/Atividade1_UFCG`. Confira os caminhos na primeira seção. O treino contínuo começa do zero nas pastas `vanilla_continuo/` e `swiglu_continuo/`. As pastas do piloto com decaimento cosseno e teto de 12 épocas permanecem separadas. A revisão `3d62d16` contém o protocolo anterior.

## Etapas

- **Semana 1** — prepare o ambiente e os dados, confira a fertilidade e a segmentação do BPE de 16 mil tokens e execute o vanilla. As chamadas ficam abaixo das definições de cada etapa.
- **Semana 2** — o melhor vanilla completa os três prompts com temperatura, top-k, top-p, penalização por repetição e a combinação de temperatura, top-p e penalização. A seção termina com a verificação do SwiGLU.
- **Semana 3** — treine o SwiGLU e compare os dois mínimos individuais de loss em `val.txt`. Para cada prompt, use temperatura 0,8, top-p 0,9 e penalidade 1,15, com até 100 tokens novos e semente 123. A etapa reutiliza as amostras compatíveis do vanilla.

## Treinamento e retomada

Os modelos usam o mesmo BPE, semente, ordem dos lotes, AdamW e FP16. O aquecimento linear dura 1,2 época. A taxa então decai com a raiz inversa do número de atualizações até o piso de 0,00004.

Cada modelo faz cinco validações por época. Depois da terceira época, três avaliações consecutivas sem queda acumulada de pelo menos 0,01 na loss de validação encerram o treino. Não há teto de épocas. Reserve espaço no Drive para os checkpoints.

| Arquivo por rodada | Conteúdo |
|---|---|
| `checkpoint.pt` | Estado para retomada a cada 500 passos e em cada validação |
| `checkpoint_epoca_NNN.pt` | Estado ao final de cada época completa |
| `checkpoint_melhor.pt` | Pesos de cada novo mínimo após o início do treino, mesmo se a queda for menor que 0,01 |
| `configuracao.json`, `metricas.csv`, `resumo.json` | Protocolo, histórico completo e resultado com SHA-256 dos pesos selecionados |
| `curvas_*.png` | Loss de treino e validação e perplexidade |

## Comparação

A pasta do vanilla contém `geracoes_semana2.csv`. A pasta `comparacao/` reúne três arquivos.

| Arquivo | Conteúdo |
|---|---|
| `melhores_checkpoints.csv` | Época, passo, tokens, loss, perplexidade, BPB e SHA-256 do melhor checkpoint de cada modelo |
| `custo_computacional.csv` | Dispositivo, parâmetros, velocidade, memória, tempo e volume total de cada rodada |
| `geracoes.csv` | Seis continuações com parâmetros de geração e identificação dos pesos |

A parada é independente. Quando os volumes de treino diferem, a comparação mede o melhor resultado observado sob a mesma política de parada. O efeito da arquitetura pode se confundir com o do volume de treino. Há uma única semente de treinamento e uma amostra por prompt e condição.

Para gerar sem treinar, carregue as definições até a seção 13, pulando as chamadas de execução. Com os pesos e o tokenizador no Drive, execute em uma célula separada

```python
projeto = preparar_ambiente()
seletor = criar_amostrador(escolher_dispositivo(), **COMBINADA[1])
print(gerar_com_checkpoint("modificado", "Nos últimos anos,", selecionar=seletor))
```

Use um novo seletor por continuação. Para consultar uma época específica, acrescente `epoca=3` à chamada de `gerar_com_checkpoint`.

# Replicação entre bases de EEG

O estudo separa três perguntas. Retirar a banda beta reduz a discriminação das mãos? A lateralização de beta no treino se associa ao desempenho em outra sessão? Quanto se ganha calibrando o modelo com 16 tentativas sem rótulo?

Uma análise adicional mede quanto se transfere de um modelo ajustado em outra base. A validação temporal do Stieger tem uma opção própria. O MI-12 permanece fora deste protocolo.

## Uma execução

Na raiz de **motor-imagery-alignment**, com o HD montado e o [uv](https://docs.astral.sh/uv/) instalado, informe uma pasta de destino fora do Git e o diretório que contém os MAT do Stieger.

```bash
bash scripts/replicate.sh "/caminho/mi-replicacao" --download --stieger "/caminho/dados_stieger" --bridge-stieger
```

Esse comando baixa apenas os MAT ausentes de OpenBMI, 2a e 2b. São 144 arquivos, com gravações contínuas grandes, em especial no OpenBMI. Confira o espaço disponível no HD antes de iniciar. Deixe o terminal aberto. O script tenta inibir a suspensão do Linux durante a execução.

Para **incluir a validação temporal** no mesmo lote, acrescente `--validate-stieger` antes de iniciar. Essa opção abre S7 a S11 pela primeira vez se estiverem disponíveis. Use-a depois de fixar o protocolo e a composição da amostra. Sem a opção, nem o inventário procura essas sessões. Em todos os casos S6 fica de fora.

### O que é reaproveitado

O script procura os seguintes arquivos em `results/stieger/`. Se eles estiverem juntos em outra pasta, use `--reports "/outra/pasta"`. Os ZIPs podem ficar fechados.

| Relatório existente | Uso |
|---|---|
| `mechanisms.zip` | Pares S3 → S5, ablações de frequência, sinal fisiológico de S3, classificadores e controles de calibração. É a referência para os três contrastes. |
| `s3-s5.zip` | Cosseno do contraste entre mãos e indicadores de EEG e cursor. As previsões de referência são conferidas contra `mechanisms.zip` nos participantes em comum. |
| `overnight.zip` | Visitas disponíveis entre S1 e S5, incluindo sessões pares quando existirem, para o modelo longitudinal. Substitui os recortes menores de perfis. |
| `transfer.zip` | Resultados da transferência nativa do Stieger entre pessoas e entre tarefas, com S1–S4 para treino e S5 para teste. |

A importação confere o formato, a separação de sessões, o inventário e a integridade dos arquivos. No formato legado de `overnight.zip`, o programa reconstrói as tabelas derivadas e admite diferenças numéricas de 10⁻¹² apenas nas inclinações de trajetória. Os relatórios sem simulação precisam manter os nomes acima. Os arquivos `*-simulation.zip` ficam separados. Os estudos repetidos da mesma pessoa não aumentam o tamanho amostral.

- `--stieger` permite completar o estudo nativo de transferência se `transfer.zip` faltar. O código original reaproveita `transfer.parts` compatível. Um relatório válido já concluído é tratado como um retrato da amostra registrada. Se só houver relatórios antigos, a transferência nativa é um cálculo novo. As varreduras anteriores não são relançadas.
- `--bridge-stieger` permite comparar direções beta em sete canais comuns. Os ZIPs dos estudos anteriores não contêm os dados necessários para esse ajuste. Na primeira execução, esta etapa lê S3 e S5 dos pares disponíveis. Se houver validação temporal no mesmo comando, ela compartilha a leitura de S5 desta etapa.
- Para usar **apenas ZIPs** do Stieger na replicação externa, omita `--stieger`, `--bridge-stieger` e `--validate-stieger`. A transferência direta entre OpenBMI e 2a continua disponível. Para consolidar exclusivamente relatórios já prontos, `bash scripts/replicate.sh --history-only` gera `results/replication/stieger-summary.zip`.
- `--ma2022 "/pasta/Ma2022"` inclui a base complementar se os EDF estiverem acessíveis. Consulte o [guia de acesso](../README.md#ma2022--left-and-right-hand-imagery). Arquivos protegidos exigem o procedimento dos autores. Não é preciso baixar novamente o arquivo do Figshare.

### Dados externos

[Lista dos 144 links diretos por participante](downloads.md). As URLs seguem os leitores do MOABB. Para usar arquivos já baixados, omita `--download`. O comando detecta as pastas da tabela. Para limitar as bases públicas, use, por exemplo, `--datasets openbmi bnci2a`. Mantenha os nomes dos arquivos, sem extrair seus conteúdos nem converter para GDF.

| Diretório dentro da raiz externa | Arquivos | Protocolo |
|---|---|---|
| [OpenBMI/](https://gigadb.org/dataset/100542) | `sess01_subj01_EEG_MI.mat` até `sess02_subj54_EEG_MI.mat`, 108 arquivos | As duas fases de treino offline rotuladas, dia 1 → dia 2. Aceita também `OpenBMI/session1/s1/…` e as demais subpastas originais. |
| [001-2014/](https://lampx.tugraz.at/~bci/database/001-2014/) | `A01T.mat` e `A01E.mat` até 09, 18 arquivos | BCI IV 2a. Treino T, avaliação E. As quatro classes entram no fluxo de calibração e previsão. A pontuação considera apenas os alvos de mão. |
| [004-2014/](https://lampx.tugraz.at/~bci/database/004-2014/) | `B01T.mat` e `B01E.mat` até 09, 18 arquivos | BCI IV 2b. Sessões 1 → 2 sem feedback. Sessões 3 → 4 e 3 → 5 com feedback. A ordem das sessões confunde a comparação de condições. |

Os testes de software usam arquivos artificiais nos formatos documentados. A rede do ambiente de desenvolvimento impediu baixar amostras reais dessas três bases. Os leitores verificam dimensões, canais, eventos e frequências, e registram falhas por participante. Confira `coverage.csv` e `visits.csv` antes de interpretar estimativas. URLs, disponibilidade e permissões de uso dependem dos respectivos provedores.

### Interrupções e falhas

Repita **o mesmo comando**. Os downloads são sequenciais. Cada arquivo novo é publicado depois da conferência do tipo de arquivo, tamanho quando informado e nome da variável MATLAB. Uma interrupção no meio de um arquivo reinicia esse arquivo. Um arquivo já presente não é sobrescrito automaticamente. Para um MAT danificado, mova o arquivo indicado para fora do diretório de entrada antes de retomar. Uma falha de download após duas tentativas interrompe os pedidos daquela base e permite prosseguir com os pares locais e as demais bases.

O progresso aparece em `results/replication/run.log`. Os resultados individuais ficam em `results/replication/participants.parts`, indexados por versão do processamento, dependências, caminho, tamanho e data de modificação dos arquivos. Sobrescrever o conteúdo preservando tamanho e data pode enganar essa verificação. Alterar apenas o texto do relatório ou as figuras não invalida a extração. Se uma base for acrescentada, as comparações entre bases são recalculadas a partir das projeções locais. Um ZIP verificado com a mesma assinatura encerra a execução sem reabrir o EEG.

Falhas de processamento produzem `partial-*.zip` quando há entradas utilizáveis, com saída diferente de zero. Um subconjunto manual incompleto também recebe o aviso de execução parcial no relatório. A ausência de sessões de seguimento do Stieger é registrada por pessoa, sem imputação. Um relatório anterior bem-sucedido é arquivado com um sufixo ao atualizar a análise. Não compartilhe os arquivos `.parts` ou os logs. Eles podem conter projeções, rótulos por tentativa ou caminhos locais.

## Contrastes e critérios fixos

1. **Contribuição de beta.** Diferença pareada de BACC em pontos percentuais (pp) entre o banco completo e o mesmo banco sem 13–30 Hz. As faixas são 5–8, 8–13, 13–30 e 30–35 Hz. Cada modelo é ajustado no treino e calibrado da mesma forma no teste. Uma diferença positiva indica perda ao remover beta. Retirar uma banda também muda a dimensão de entrada e a PCA.
2. **Fisiologia e classificação.** Correlação de Spearman entre a lateralização de beta em C3/C4 no treino e a BACC de banda larga calibrada no teste. Para cada mão, estima-se 10 log₁₀ da razão de potência entre tarefa e linha de base, separadamente em cada hemisfério. Calcula-se ipsilateral menos contralateral, com o mesmo peso para as mãos. A linha de base vai de −1,5 a −0,5 s e a tarefa de +0,75 a +1,75 s em relação à pista. Usam-se janelas de Hann de um segundo, com início arredondado para baixo na grade amostral. Valores positivos são compatíveis com supressão contralateral relativamente maior. Também se observam mu (8–13 Hz) e O1/O2 quando disponíveis. A associação pode refletir a pista visual ou artefatos e não identifica uma fonte cortical.
3. **Calibração.** Diferença pareada entre a BACC após translação e a original em 5–35 Hz. As primeiras 16 tentativas válidas de cada visita ajustam uma média sem rótulos. Todas as condições são avaliadas a partir da 17ª na mesma sequência. Na regressão logística, a translação equivale a alterar o limiar. O código verifica as margens e decisões. AUC e acertos por mão ajudam a distinguir discriminação de viés de resposta.

### Processamento local

- A unidade é o participante. O modelo usa direita = 1 e esquerda = 2. O OpenBMI fornece `EEG_MI_train`, EEG a 1.000 Hz, `t` diretamente como índice da pista segundo o leitor do MOABB e `y_dec`. A fase online fica fora. No BNCI, `trial` é um índice MATLAB iniciado em 1. A pista ocorre 2 s depois em 2a e 3 s depois em 2b, a 250 Hz. Os códigos das duas mãos são invertidos para a convenção do projeto. Os três canais de EOG são excluídos. O 2b tem três derivações bipolares e o feedback contínuo pode influenciar o EEG.
- O fluxo usa somente o trecho [−2, +2) s. Descarta tentativas incompletas e sinais não finitos ou constantes. Preserva ordem, referência original e tentativas marcadas retrospectivamente como artefato. Filtra cada tentativa desde o início com Butterworth causal de ordem 4 e passa-baixas de ordem 8 a 55 Hz. Calcula covariâncias OAS em [0,5, 2) s. A grade tem 250 Hz nos novos dados externos e 200 Hz no teste temporal para reproduzir o processamento local do Stieger.
- Referência riemanniana, espaço tangente, padronização, PCA sem branqueamento até 16 componentes de posto não nulo e regressão logística L2 com C = 1 usam apenas a origem. O cosseno de contrastes entre mãos é uma descrição após a classificação, calculada no espaço do treino. A análise é uma reprodução cronológica offline. O Ma2022 só fornece janelas de imagética já processadas. Usa os primeiros 2 s, treino no dia 1 e teste nos dias 2–4 disponíveis. A ordem é a do arquivo, sem estimativa de ERD/ERS ou inferência de tempo real.
- No **Stieger S1–S5**, um modelo exploratório de intercepto aleatório por pessoa, estimado por REML, usa a numeração original das visitas de quem tem ao menos duas observações válidas por desfecho. Os modelos de acerto tardio incluem sessão, média pessoal do marcador e desvio do marcador em relação a essa média. Os intervalos de Wald são aproximados. A lateralização do relatório `overnight` mede log-potência sem linha de base.
- Na **validação temporal opcional**, a mesma pessoa fornece S5 para treino e todas as visitas disponíveis de S7 a S11 para teste. O modelo de S5 fica fixo. A calibração recomeça a cada sessão. A primeira metade dos seis blocos fornece a lateralização inicial e a segunda fornece acerto tardio no cursor. As associações entre mudanças médias dessas medidas desde S5 são descritivas. O seguimento pode ser seletivo e as visitas de avaliação compartilham um treino. Não há atribuição causal à prática.

### Direção compartilhada

Usam-se FC1, FC2, C3, Cz, C4, CP1 e CP2 nessa ordem. A representação é beta a 250 Hz com covariância OAS, branqueamento simétrico pela média de covariâncias, matriz logarítmica e centralização. No teste, somente as primeiras 16 tentativas definem a referência. Cada pessoa fornece uma direção de norma unitária de regressão logística balanceada, sem intercepto. Os pesos da média normalizada de doadores são fixos. A base de teste inteira fica fora do ajuste supervisionado do modelo externo. Na própria base, exclui-se a pessoa avaliada. A combinação de escores pessoais e coletivos usa proporção 50/50. Os sensores têm nomes em comum, mas as referências, montagens e tarefas diferem. Um resultado acima do acaso mostra transportabilidade sob essa calibração. Não demonstra uma representação única ou ideal.

### Inferência

Calculam-se médias por participante dentro de cada condição antes da análise de grupo. A BACC é a média dos acertos das duas mãos. Participantes recebem pesos iguais. Os IC de 95% são percentis de 10.000 reamostragens de pessoas, com recálculo dos postos para correlações. Não se combinam tentativas de laboratórios diferentes como réplicas independentes.

Os testes bilaterais usam inversão de sinais das diferenças pareadas sob simetria ou permutação de participantes para Spearman. Enumeram-se os rearranjos quando cabem em 49.999 amostras. Caso contrário usa-se Monte Carlo com correção de uma unidade. Abaixo de três pessoas ou com postos constantes, a inferência correspondente fica indisponível. O ajuste de Holm preserva as famílias planejadas.

| Família | Comparações |
|---|---|
| Replicação externa | Três contrastes em OpenBMI e 2a, seis testes no total |
| Validação temporal opcional | Os mesmos três contrastes em S5 → S7–S11 |
| Transferência entre bases | BACC menos 50% em OpenBMI → 2a e 2a → OpenBMI, condicional aos modelos treinados |

A descoberta S3 → S5, 2b, Ma2022 e os demais controles são descritivos na síntese. Os intervalos não têm ajuste simultâneo. Uma estimativa imprecisa não estabelece equivalência. Falta definir a menor diferença com relevância prática antes de selecionar hipóteses para o MI-12.

## Ler o resultado

Abra `results/replication/report.zip` e comece pelo `README.md` e por `figures/comparison.pdf`. A figura também está em PNG e SVG. Confira a situação da execução e a cobertura antes de usar os valores de p.

- `performance.csv` contém médias de BACC, AUC e acerto por mão. `scores.csv` guarda os resultados de cada pipeline por participante e par de sessões.
- `participants.csv`, `paired.csv` e `statistics.csv` separam os dados por pessoa, por par e os testes por base. `visits.csv` inclui cobertura e fisiologia das novas visitas.
- `transfer.csv` e `transfer_statistics.csv` separam modelos externos, pessoais e combinados. `stieger/` inclui as tabelas históricas disponíveis e os modelos longitudinais.
- `coverage.csv` e `manifest.json` identificam ausências, falhas, versões, sessões reservadas e assinaturas. Tabelas sem dados são omitidas. Os ZIPs contêm resultados individuais pseudonimizados, sem EEG bruto, rótulos por tentativa ou pesos ajustados. Trate-os como dados de pesquisa.

### Fontes de protocolo

[Lee2019_MI no MOABB](https://github.com/NeuroTechX/moabb/blob/11005f45a08af233bd97ac5379a432f967f2a8c7/moabb/datasets/Lee2019.py) · [Leitores de 2a e 2b](https://github.com/NeuroTechX/moabb/blob/11005f45a08af233bd97ac5379a432f967f2a8c7/moabb/datasets/bnci/bnci_2014.py) · [Eventos BNCI](https://github.com/NeuroTechX/moabb/blob/11005f45a08af233bd97ac5379a432f967f2a8c7/moabb/datasets/bnci/base.py) · [Stieger](stieger.md) · [Mecanismos](mechanisms.md) · [Transferência nativa](transfer.md) · [Ma2022](https://doi.org/10.1038/s41597-022-01647-1)

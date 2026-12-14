######################################################
## Modelos de Previsão - Trabalho de Grupo 2026/27                          
## Grupo 6 - Alemanha (Norte)                                                
######################################################

# Bibliotecas
library(psych)
library(ggplot2)
library(lsr)
library(reshape2)
library(corrplot)
library(caret)
library(car)
library(rpart)
library(rpart.plot)
library(partykit)
library(gbm)
library(ranger)

###################################################################################
# Etapa 1 - Business Understanding: definição do problema e escolha das variáveis
###################################################################################

# PROBLEMA: estimar o preço (variável "price", em euros) de um carro anunciado
# no Norte da Alemanha, a partir das suas características (marca, idade,
# quilómetros, potência, combustível, entre outros)
# Como o preço é uma variável quantitativa contínua, é um problema de regressão

# Leitura da base de dados
# (o ficheiro usa "," como separador de colunas e "." como separador decimal)
Dados <- read.csv("BD_Carros_Alemanha_Norte.csv.gz", header = TRUE, sep = ",",
                  dec = ".", encoding = "UTF-8")

# Dimensão e estrutura da base de dados
dim(Dados)   # 8000 linhas (anúncios) e 75 colunas (variáveis)
str(Dados)

# Percentagem de valores omissos (NA ou texto vazio) por variável
pct_NA <- sapply(Dados, function(x) round(mean(is.na(x) | x == "") * 100, 1))
sort(pct_NA, decreasing = TRUE)

# Variáveis constantes (só têm um valor, logo não ajudam a prever nada)
sapply(Dados[, c("price_currency", "country_code")], table)

# Porque usamos is_used e não is_new: is_new quase não varia (só 19 carros novos)
table(Dados$is_new, Dados$is_used, dnn = c("is_new", "is_used"))

############# Construção das 14 variáveis preditoras e variável alvo ##############

BD <- data.frame(price = Dados$price)

#-------------------------------- Numéricas (5) ----------------------------------#

# 1. age: anos desde o 1.º registo
#    Data de referência = 01-12-2025 (o registo mais recente na base é de nov 2025)
#    Usa-se a data completa (ano e mês), para maior precisão
data_ref <- as.Date("2025-12-01")
BD$age <- as.numeric(data_ref - as.Date(Dados$registration_date)) / 365.25

# Os 10 carros sem data de registo são todos novos (is_new = TRUE), logo idade=0
BD$age[is.na(BD$age) & as.logical(Dados$is_new)] <- 0

# Arredondar a 2 casas e garantir que não há idades negativas
BD$age <- round(pmax(BD$age, 0), 2)

# 2. km: quilometragem
BD$km <- Dados$mileage_km_raw

# 3. power_hp: potência em cavalos (substitui o peso e a cilindrada)
BD$power_hp <- Dados$power_hp

# 4. nr_prev_owners: n.º de donos anteriores
BD$nr_prev_owners <- Dados$nr_prev_owners

# 5. n_equip: total de equipamentos (conforto, multimédia, extras e segurança)
n_equip <- function(x) ifelse(is.na(x) | x == "" | x == "[]", 0,
                              lengths(strsplit(x, "', '")))
BD$n_equip <- n_equip(Dados$equipment_comfort) + 
  n_equip(Dados$equipment_entertainment) +
  n_equip(Dados$equipment_extra) +
  n_equip(Dados$equipment_safety)

#-------------------------------- Binárias (3) ----------------------------------#

# 6. is_used: 1 = usado, 0 = novo ou seminovo (a partir de is_used)
BD$is_used <- as.integer(as.logical(Dados$is_used))

# 7. service_history: 1 = tem histórico de revisões completo, 0 = caso contrário
BD$service_history <- as.integer(as.logical(Dados$has_full_service_history))

# 8. seller_type: 1 = stand, 0 = particular
BD$seller_type <- as.integer(Dados$seller_type == "Dealer")

#-------------------------------- Categóricas (6) -------------------------------#

# 9. brand: marcas com menos de 50 anúncios agrupadas em
# "Outras (luxo)" e "Outras (generalistas)"

# n.º de anúncios e mediana do preço por marca
freq_marca <- table(Dados$make)
mediana_marca <- tapply(Dados$price, Dados$make, median, na.rm = TRUE)

resumo_marcas <- data.frame(n = as.vector(freq_marca[names(mediana_marca)]),
                            mediana_preco = as.vector(mediana_marca),
                            row.names = names(mediana_marca))

# só as marcas raras (< 50 anúncios), da mais cara para a mais barata
resumo_marcas[resumo_marcas$n < 50, ][order(-resumo_marcas$mediana_preco[resumo_marcas$n < 50]), ]

brand_lux <- c("Aston Martin", "Bugatti", "Maybach", "Rolls-Royce")

freq_brand  <- table(Dados$make)
rare_brand <- names(freq_brand[freq_brand < 50])
BD$brand <- ifelse(Dados$make %in% rare_brand,
                   ifelse(Dados$make %in% brand_lux, "Outras (luxo)",
                          "Outras (generalistas)"),
                   Dados$make)

# 10. model: modelos com 25 ou mais anúncios mantêm-se. Os restantes 
# (e os sem modelo) passam a "Marca - outro"
freq_model <- table(Dados$model[Dados$model != ""])
freq_model_name <- names(freq_model[freq_model >= 25])
BD$model <- ifelse(Dados$model %in% freq_model_name, Dados$model,
                    paste(Dados$make, "- outro"))

# 11. fuel: CNG, LPG e "Others" (10 carros) são transformados em NA 
# e serão tratados na limpeza (Etapa 2)
BD$fuel <- trimws(tolower(Dados$fuel_category))
BD$fuel[!BD$fuel %in% c("gasoline", "diesel", "electric", "electric/gasoline", "electric/diesel")] <- NA

# 12. body_type: normalizam-se as categorias e agrupam-se as restantes
# em "other", para evitar um número excessivo de categorias
BD$body_type <- trimws(tolower(Dados$body_type))
BD$body_type[BD$body_type %in% "station wagon/van"] <- "van"
BD$body_type[!BD$body_type %in% c("off-road/pick-up", "sedan", "station wagon", "coupe", "convertible", "compact", "van")] <- "other"

# 13. gearbox: semi-automática junta-se à automática. Carros sem
# informação são transformados em NA e serão tratados na limpeza
# (Etapa 2)
BD$gearbox <- trimws(tolower(Dados$transmission))
BD$gearbox[BD$gearbox %in% "semi-automatic"] <- "automatic"
BD$gearbox[!BD$gearbox %in% c("automatic", "manual")] <- NA

# 14. drive_train: os omissos passam a categoria própria "desconhecida"
BD$drive_train <- trimws(tolower(Dados$drive_train))
BD$drive_train[BD$drive_train %in% "front wheel drive"] <- "front_wheel"
BD$drive_train[BD$drive_train %in% "rear wheel drive"]  <- "rear_wheel"
BD$drive_train[!BD$drive_train %in% c("4wd", "front_wheel", "rear_wheel")] <- "desconhecida"

# Converter as qualitativas em fatores
for (v in c("brand", "model", "fuel", "body_type", "gearbox", "drive_train")) {
  BD[[v]] <- as.factor(BD[[v]])
}

############# Resumo da base de dados final ##############


dim(BD)        # 8000 linhas e 15 colunas (preço + 14 preditoras)
str(BD)
summary(BD)

# Valores omissos por variável (serão tratados na Etapa 2)
colSums(is.na(BD))

# Estatísticas descritivas das variáveis quantitativas
describe(BD[, c("price", "age", "km", "power_hp", "nr_prev_owners", "n_equip")])

# Correlação de Spearman (robusta aos outliers do preço) com o preço
round(cor(BD[, c("price", "age", "km", "power_hp", "nr_prev_owners", "n_equip")],
          method = "spearman", use = "pairwise.complete.obs")[, "price"], 2)

# Mediana do preço por categoria (confirma a utilidade das qualitativas e binárias)
sort(round(tapply(BD$price, BD$brand, median)))
round(tapply(BD$price, BD$fuel, median))
round(tapply(BD$price, BD$body_type, median))
round(tapply(BD$price, BD$gearbox, median))
round(tapply(BD$price, BD$drive_train, median))
round(tapply(BD$price, BD$is_used, median))
round(tapply(BD$price, BD$service_history, median))
round(tapply(BD$price, BD$seller_type, median))
nlevels(BD$model)   # n.º de categorias do modelo após o agrupamento

# Guardar a base de dados com as variáveis escolhidas (ponto de partida da Etapa 2)
write.csv(BD, "BD_Carros_Etapa1.csv", row.names = FALSE)

######### Justificação estatística da escolha das variáveis (pré-seleção) ###############
# As 14 variáveis escolhidas estão associadas ao preço e as variáveis que ficaram de fora 
# são redundantes, quase constantes ou pouco associadas.
# Medidas usadas:
#   - 2 variáveis quantitativas: correlação de Pearson
#   - variável ordinal/contagem vs quantitativa: correlação de Spearman
#   - variável qualitativa vs quantitativa: Eta (a partir da ANOVA)
# A análise exploratória completa (gráficos, outliers) é realizada nas Etapas 3 e 4.


#------------------- A) Variáveis quantitativas vs preço --------------------------------#
vars_quant <- c("age", "km", "power_hp", "n_equip")

# 1: Correlação de Pearson
pearson <- sapply(vars_quant, function(v) cor(BD[[v]], BD$price, use = "complete.obs"))
round(pearson, 3)

# 2: Correlação de Spearman
spearman <- sapply(vars_quant, function(v) cor(BD[[v]], BD$price, method = "spearman",
                                              use = "complete.obs"))
round(spearman, 3)

# Exemplo com teste de significância
cor.test(BD$power_hp, BD$price)                                          # Pearson
cor.test(BD$power_hp, BD$price, method = "spearman", exact = FALSE)      # Spearman

#------------------- B) N.º de donos  vs preço --------------------------------#
(rho_donos <- cor.test(x = BD$nr_prev_owners, y = BD$price, method = "spearman",
                       exact = FALSE))

#------------------- C) Variáveis binárias e categóricas vs preço (Eta) -----------------#
vars_cat <- c("is_used", "service_history", "seller_type",
              "brand", "model", "fuel", "body_type", "gearbox", "drive_train")

calc_eta <- function(x, y) {
  d <- data.frame(y = y, x = as.factor(x))
  anova_ <- aov(y ~ x, data = d)
  sqrt(etaSquared(anova_)[, 1])
}

# 1: Eta calculado sobre o preço
eta <- sapply(vars_cat, function(v) calc_eta(BD[[v]], BD$price))
round(eta, 3)

# O Eta do "model" (104 categorias) pode ser influenciado pelo elevado número
# de categorias, pelo que foi interpretado com cautela.

# Exemplo detalhado para a marca
describeBy(BD$price, BD$brand)
anova_ <- aov(price ~ brand, BD)
summary(anova_)
(Eta_ <- sqrt(etaSquared(anova_)[, 1]))

#------------------- D) Tabela-resumo: associação de cada preditora com o preço ---------#
tab_assoc <- data.frame(
  variavel = c(vars_quant, "nr_prev_owners", vars_cat),
  tipo     = c(rep("quantitativa", 4), "contagem (ordinal)",
               rep("binária", 3), rep("categórica", 6)),
  pearson  = c(round(pearson, 3), NA, rep(NA, length(vars_cat))), 
  spearman = c(round(spearman, 3), round(rho_donos$estimate, 3), rep(NA, length(vars_cat))),
  eta      = c(rep(NA, 5), round(eta, 3)),
  row.names = NULL)
tab_assoc

######## Justificação das exclusões (variáveis com >= 80% de valores preenchidos) ########

# Variáveis com pelo menos 80% de valores preenchidos
pct_preenchido <- 100 - pct_NA
names(pct_preenchido[pct_preenchido >= 80])

#------------------- E) Redundância com a potência --------------------------------------#
# Peso, cilindrada e potência em kW medem quase o mesmo que a potência em cv
redund <- data.frame(price               = Dados$price,
                     power_hp            = Dados$power_hp,
                     power_kw            = Dados$power_kw,
                     cylinders_volume_cc = Dados$cylinders_volume_cc,
                     weight_kg           = as.numeric(gsub("[^0-9]", "", Dados$weight_kg)),
                     cylinders           = Dados$cylinders)
(cor_redund <- round(cor(redund, use = "pairwise.complete.obs"), 2))
corrplot(cor_redund, method = "number", type = "upper")

#------------------- F) Associação com o preço das variáveis excluídas ------------------#
# Calcula-se a mesma medida para as variáveis que ficaram de fora, para mostrar que a
# associação com o preço é fraca (ou que são redundantes).
excl_quant <- c("nr_seats", "nr_doors", "ratings_count", "ratings_recommend_percentage")
excl_cat   <- c("body_color", "paint_type", "upholstery", "upholstery_color",
                "has_particle_filter", "non_smoking", "is_rental", "price_negotiable",
                "is_preregistered", "vehicle_type", "had_accident", "is_new")

pearson_excl <- sapply(excl_quant, function(v) cor(Dados[[v]], Dados$price, use = "complete.obs"))
round(pearson_excl, 3)
spearman_excl <- sapply(excl_quant, function(v) cor(Dados[[v]], Dados$price,
                                                   method = "spearman", use = "complete.obs"))
round(spearman_excl, 3)

eta_excl <- sapply(excl_cat, function(v) {
  x <- Dados[[v]]
  x[x == ""] <- NA
  calc_eta(x, Dados$price)
})
round(eta_excl, 3)

#------------------- G) Tabela das variáveis excluídas e motivo -------------------------#
tab_excl <- data.frame(
  variavel = c("id", "description", "model_version", "seller_company_name", "street",
               "price_currency", "country_code", "vehicle_type", "had_accident", "is_new",
               "offer_type", "is_preregistered",
               "price_tax_deductible", "price_negotiable",
               "mileage_km", "power_kw", "cylinders", "cylinders_volume_cc", "weight_kg",
               "seller_is_dealer", "primary_fuel", "body_color_original",
               "ratings_average", "ratings_count", "ratings_recommend_percentage",
               "nr_seats", "nr_doors", "body_color", "paint_type", "upholstery",
               "upholstery_color", "has_particle_filter", "non_smoking", "is_rental",
               "zip", "city", "latitude", "longitude"),
  motivo = c(rep("Identificador ou texto livre (quase um valor por anúncio)", 5),
             rep("Constante (um só valor)", 2),
             "Quase constante (99% 'Car')", "Quase constante (1 acidente)",
             "Quase constante (19 novos); substituída por is_used",
             "Redundante com is_used", "Redundante com is_used (seminovos)",
             "Ligada ao IVA do próprio preço (data leakage)",
             "Condição do anúncio, não característica do carro",
             "Redundante (= mileage_km_raw em texto)", "Redundante (= power_hp / 1,36)",
             rep("Redundante com a potência", 3),
             "Redundante (= seller_type)", "Redundante com fuel_category",
             "Redundante com body_color (1600+ nomes comerciais)",
             rep("Avaliação do vendedor, não do carro", 3),
             rep("Associação fraca com o preço", 4),
             "Associação moderada (ver nota abaixo)",
             rep("Associação fraca com o preço", 4),
             rep("Localização: todos os anúncios são da mesma região", 4)))
tab_excl


##########################################################################################
# Etapa 2 - Limpeza dos dados (tratamento de valores omissos, outliers, etc)
##########################################################################################

# Linhas exatamente iguais seriam o mesmo anúncio repetido
sum(duplicated(BD))
BD <- BD[!duplicated(BD), ]
dim(BD)

# N.º e % de valores omissos por variável
colSums(is.na(BD))
round(colMeans(is.na(BD)) * 100, 1)

#----- power_hp (8), fuel (11) e gearbox (37): eliminar as linhas -----------------------#
# São poucos casos e não conseguimos encontrar o valor/nome correto, por isso 
# decidimos eliminá-los (quase não altera os dados). fuel=NA corresponde aos 
# carros a GPL, GNV e "Others", categorias demasiado raras)
BD <- BD[!is.na(BD$power_hp) & !is.na(BD$fuel) & !is.na(BD$gearbox), ]
dim(BD)

#------- nr_prev_owners (1267): substituir valores omissos pela mediana -----------------#
# São demasiados casos para eliminar
# Neste caso a mediana é 1 dono
(mediana_donos <- median(BD$nr_prev_owners, na.rm = TRUE))
BD$nr_prev_owners[is.na(BD$nr_prev_owners)] <- mediana_donos

# Confirmar que já não há valores omissos
colSums(is.na(BD))

######################################## Outliers ########################################
# Regra do boxplot: é outlier o valor abaixo de Q1 - 1,5*IQR ou acima de Q3 + 1,5*IQR

#--------------------- Variável alvo: price ---------------------------------------------#
boxplot(BD$price, main = "Preço (antes da limpeza)", col = "lightgrey")
summary(BD$price)

(lim_sup_preco <- boxplot.stats(BD$price)$stats[5])   # limite superior do boxplot
sum(BD$price > lim_sup_preco)                         # n.º de carros acima do limite

# Os outliers do preço são carros de luxo/desportivos muito raros (até 7 milhões de
# euros, como por exemplo o Bugatti). Distorcem muito a regressão linear e não representam o
# mercado típico, por isso são eliminados. O modelo fica para carros até este limite
BD <- BD[BD$price <= lim_sup_preco, ]
dim(BD)

boxplot(BD$price, main = "Preço (depois da limpeza)", col = "lightgrey")

# Os preços muito baixos (300 a 1000 euros) não são outliers pela regra do boxplot e
# correspondem a carros antigos com muitos km, por isso são valores plausíveis e ficam.
BD[BD$price < 1000, c("price", "age", "km", "brand")]

#--------------------- Preditoras quantitativas ----------------------------------------#
par(mfrow = c(2, 2))
boxplot(BD$age,      main = "Idade (anos)",      col = "lightgrey")
boxplot(BD$km,       main = "Quilometragem",     col = "lightgrey")
boxplot(BD$power_hp, main = "Potência (cv)",     col = "lightgrey")
boxplot(BD$n_equip,  main = "N.º equipamentos",  col = "lightgrey")
par(mfrow = c(1, 1))

# N.º de outliers em cada variável
sapply(BD[, c("age", "km", "power_hp", "n_equip")],
       function(x) length(boxplot.stats(x)$out))

# Os valores extremos das preditoras são plausíveis (carros antigos, com muitos km
# ou muito potentes): não são erros, por isso mantêm-se. Eliminá-los faria perder
# informação real sobre os carros mais velhos e mais potentes.
summary(BD[, c("age", "km", "power_hp", "n_equip")])

################################ Base de dados limpa #####################################

# Remover categorias que ficaram sem carros depois da limpeza
BD <- droplevels(BD)

dim(BD)
summary(BD)

# Guardar a base de dados limpa
write.csv(BD, "BD_Carros_Etapa2.csv", row.names = FALSE)

##########################################################################################
# Etapa 3 - Analisar gráficos e estatísticas descritivas das variáveis
##########################################################################################
par(mfrow = c(1, 1))

# Trabalha-se sobre o BD limpo da Etapa 2 (7404 carros, 15 variáveis).
BD <- read.csv("BD_Carros_Etapa2.csv", header = TRUE, sep = ",", dec = ".", 
               encoding = "UTF-8", stringsAsFactors = TRUE)

# Resumo sobre as variáveis da base de dados
summary(BD)
dim(BD)

# Correção do tipo das variáveis binárias (0/1 -> factor). 
# Estas variáveis na Etapa 1 foram passadas para numéricas, 
# Nesta Etapa passam a fator para o R as tratar como categoria, 
# garantindo a construção correta dos gráficos. 
BD$is_used         <- as.factor(BD$is_used)
BD$service_history <- as.factor(BD$service_history)
BD$seller_type     <- as.factor(BD$seller_type)

# Resumo sobre as variáveis (após a correção do tipo)
summary(BD)

################ Analise Univariada - Variavel Quantitativa: price ################

summary(BD$price)

# boxplot
boxplot(BD$price, main="Preço - distribuição", col="lightgrey")

# histograma
hist(BD$price, main="Preço - distribuição", col="lightgrey")

################ Analise Univariada - Variavel Quantitativa: age ################

summary(BD$age)

# boxplot
boxplot(BD$age, main="Idade - distribuição", col="lightgrey")

# histograma
hist(BD$age, main="Idade - distribuição", col="lightgrey")

################ Analise Univariada - Variavel Quantitativa: km ################

summary(BD$km)

# boxplot
boxplot(BD$km, main="Quilometragem - distribuição", col="lightgrey")

# histograma
hist(BD$km, main="Quilometragem - distribuição", col="lightgrey")

################ Analise Univariada - Variavel Quantitativa: power_hp ################

summary(BD$power_hp)

# boxplot
boxplot(BD$power_hp, main="Potência (cv) - distribuição", col="lightgrey")

# histograma
hist(BD$power_hp, main="Potência (cv) - distribuição", col="lightgrey")

################ Analise Univariada - Variavel Quantitativa: nr_prev_owners ################

summary(BD$nr_prev_owners)

# boxplot
boxplot(BD$nr_prev_owners, main="N.º de donos anteriores - distribuição", col="lightgrey")

# histograma
hist(BD$nr_prev_owners, main="N.º de donos anteriores - distribuição", col="lightgrey")

################ Analise Univariada - Variavel Quantitativa: n_equip ################

summary(BD$n_equip)

# boxplot
boxplot(BD$n_equip, main="N.º de equipamentos - distribuição", col="lightgrey")

# histograma
hist(BD$n_equip, main="N.º de equipamentos - distribuição", col="lightgrey")

####################### Analise Univariada - Variaveis Quantitativas #####################

# Estatisticas descritivas diversas
describe(BD[, c("price", "age", "km", "power_hp", "nr_prev_owners", "n_equip")])

################## Analise Univariada - Variavel Qualitativa: is_used ##################

# bar plot
coords <- table(BD$is_used)

# Tabela de frequências absolutas (n) e relativas (%)
(freq_is_used <- cbind(n = table(BD$is_used), "%" = round(prop.table(table(BD$is_used)) * 100, 1)))

p <- barplot(coords, ylim=c(0,8000), main="Usado (1) / Novo ou seminovo (0) - frequências", col="lightgrey")
text(x = p, y = coords, label = coords, cex = 0.8, pos = 3, col = "blue")

################## Analise Univariada - Variavel Qualitativa: service_history ##################

# bar plot
coords <- table(BD$service_history)

# Tabela de frequências absolutas (n) e relativas (%)
(freq_service_history <- cbind(n = table(BD$service_history), "%" = round(prop.table(table(BD$service_history)) * 100, 1)))

p <- barplot(coords, ylim=c(0,7000), main="Histórico de revisões completo - frequências", col="lightgrey")
text(x = p, y = coords, label = coords, cex = 0.8, pos = 3, col = "blue")

################## Analise Univariada - Variavel Qualitativa: seller_type ##################

# bar plot
coords <- table(BD$seller_type)

# Tabela de frequências absolutas (n) e relativas (%)
(freq_seller_type <- cbind(n = table(BD$seller_type), "%" = round(prop.table(table(BD$seller_type)) * 100, 1)))

p <- barplot(coords, ylim=c(0,7500), main="Stand (1) / Particular (0) - frequências", col="lightgrey")
text(x = p, y = coords, label = coords, cex = 0.8, pos = 3, col = "blue")

################## Analise Univariada - Variavel Qualitativa: brand ##################

# bar plot
coords <- table(BD$brand)

# Tabela de frequências absolutas (n) e relativas (%)
(freq_brand <- cbind(n = table(BD$brand), "%" = round(prop.table(table(BD$brand)) * 100, 1)))

p <- barplot(coords, ylim=c(0,3000), main="Marca - frequências", col="orange")
text(x = p, y = coords, label = coords, cex = 0.8, pos = 3, col = "blue")

################## Analise Univariada - Variavel Qualitativa: fuel ##################

# bar plot
coords <- table(BD$fuel)

# Tabela de frequências absolutas (n) e relativas (%)
(freq_fuel <- cbind(n = table(BD$fuel), "%" = round(prop.table(table(BD$fuel)) * 100, 1)))

p <- barplot(coords, ylim=c(0,4000), main="Combustível - frequências", col="orange")
text(x = p, y = coords, label = coords, cex = 0.8, pos = 3, col = "blue")

################## Analise Univariada - Variavel Qualitativa: body_type ##################

# bar plot
coords <- table(BD$body_type)

# Tabela de frequências absolutas (n) e relativas (%)
(freq_body_type <- cbind(n = table(BD$body_type), "%" = round(prop.table(table(BD$body_type)) * 100, 1)))

p <- barplot(coords, ylim=c(0,3500), main="Carroçaria - frequências", col="orange")
text(x = p, y = coords, label = coords, cex = 0.8, pos = 3, col = "blue")

################## Analise Univariada - Variavel Qualitativa: gearbox ##################

# bar plot
coords <- table(BD$gearbox)

# Tabela de frequências absolutas (n) e relativas (%)
(freq_gearbox <- cbind(n = table(BD$gearbox), "%" = round(prop.table(table(BD$gearbox)) * 100, 1)))

p <- barplot(coords, ylim=c(0,7500), main="Caixa - frequências", col="orange")
text(x = p, y = coords, label = coords, cex = 0.8, pos = 3, col = "blue")

################## Analise Univariada - Variavel Qualitativa: drive_train ##################

# bar plot
coords <- table(BD$drive_train)

# Tabela de frequências absolutas (n) e relativas (%)
(freq_drive_train <- cbind(n = table(BD$drive_train), "%" = round(prop.table(table(BD$drive_train)) * 100, 1)))

p <- barplot(coords, ylim=c(0,4000), main="Tração - frequências", col="orange")
text(x = p, y = coords, label = coords, cex = 0.8, pos = 3, col = "blue")


################## Analise Univariada - Variavel Qualitativa: model ######################
# O modelo tem cerca de 100 categorias (demasiadas para um bar plot legível),
# por isso apresenta-se apenas a tabela de frequências
# Tabela de frequências absolutas (n) e relativas (%)
(freq_model <- cbind(n = table(BD$model), "%" = round(prop.table(table(BD$model)) * 100, 1)))

######## Analise Bivariada - Variavel qualitativa (is_used) e quantitativa (price) ########

# violin plots with included boxplots
ggplot(BD, aes(x=is_used, y=price)) +
  geom_violin(width=1,trim=FALSE)+
  geom_boxplot(width=0.1, color="grey", alpha=0.2)

describeBy(BD$price, BD$is_used)

######## Analise Bivariada - Variavel qualitativa (service_history) e quantitativa (price) ########

# violin plots com boxplots
ggplot(BD, aes(x=service_history, y=price)) +
  geom_violin(width=1,trim=FALSE)+
  geom_boxplot(width=0.1, color="grey", alpha=0.2)

describeBy(BD$price, BD$service_history)


######## Analise Bivariada - Variavel qualitativa (seller_type) e quantitativa (price) #########
# violin plots com boxplots
ggplot(BD, aes(x=seller_type, y=price)) +
  geom_violin(width=1,trim=FALSE)+
  geom_boxplot(width=0.1, color="grey", alpha=0.2)

describeBy(BD$price, BD$seller_type)

######## Analise Bivariada - Variavel qualitativa (brand) e quantitativa (price) ########
# violin plots com boxplots
ggplot(BD, aes(x=brand, y=price)) +
  geom_violin(width=1,trim=FALSE)+
  geom_boxplot(width=0.1, color="grey", alpha=0.2)

describeBy(BD$price, BD$brand)

######## Analise Bivariada - Variavel qualitativa (fuel) e quantitativa (price) ########
# violin plots com boxplots
ggplot(BD, aes(x=fuel, y=price)) +
  geom_violin(width=1,trim=FALSE)+
  geom_boxplot(width=0.1, color="grey", alpha=0.2)

describeBy(BD$price, BD$fuel)

######## Analise Bivariada - Variavel qualitativa (body_type) e quantitativa (price) ########
# violin plots com boxplots
ggplot(BD, aes(x=body_type, y=price)) +
  geom_violin(width=1,trim=FALSE)+
  geom_boxplot(width=0.1, color="grey", alpha=0.2)

describeBy(BD$price, BD$body_type)

######## Analise Bivariada - Variavel qualitativa (gearbox) e quantitativa (price) ########
# violin plots com boxplots
ggplot(BD, aes(x=gearbox, y=price)) +
  geom_violin(width=1,trim=FALSE)+
  geom_boxplot(width=0.1, color="grey", alpha=0.2)

describeBy(BD$price, BD$gearbox)

######## Analise Bivariada - Variavel qualitativa (drive_train) e quantitativa (price) ########
# violin plots com boxplots
ggplot(BD, aes(x=drive_train, y=price)) +
  geom_violin(width=1,trim=FALSE)+
  geom_boxplot(width=0.1, color="grey", alpha=0.2)

describeBy(BD$price, BD$drive_train)

##########################################################################################
# Etapa 4 - Analisar correlação entre as variáveis
##########################################################################################

par(mfrow = c(1, 1))

############### Analise Bivariada - 2 Variaveis quantitativas: price e age ###############

lm.age <- lm(price ~ age, data = BD)

# Diagrama de dispersão com linha de regressão
plot(BD$age, BD$price, pch = 20, xlab = "Idade (anos)", ylab = "Preço", main = "Preço vs Idade (anos)")
abline(lm.age, lwd = 2, col = "blue")

# Correlação linear de Pearson
cor(BD$age, BD$price)

############### Analise Bivariada - 2 Variaveis quantitativas: price e km ###############

lm.km <- lm(price ~ km, data = BD)

# Diagrama de dispersão com linha de regressão
plot(BD$km, BD$price, pch = 20, xlab = "Quilometragem", ylab = "Preço", main = "Preço vs Quilometragem")
abline(lm.km, lwd = 2, col = "blue")

# Correlação linear de Pearson
cor(BD$km, BD$price)

############### Analise Bivariada - 2 Variaveis quantitativas: price e power_hp ###############

lm.power_hp <- lm(price ~ power_hp, data = BD)

# Diagrama de dispersão com linha de regressão
plot(BD$power_hp, BD$price, pch = 20, xlab = "Potência (cv)", ylab = "Preço", main = "Preço vs Potência (cv)")
abline(lm.power_hp, lwd = 2, col = "blue")

# Correlação linear de Pearson
cor(BD$power_hp, BD$price)

############### Analise Bivariada - 2 Variaveis quantitativas: price e n_equip ###############

lm.n_equip <- lm(price ~ n_equip, data = BD)

# Diagrama de dispersão com linha de regressão
plot(BD$n_equip, BD$price, pch = 20, xlab = "N.º de equipamentos", ylab = "Preço", main = "Preço vs N.º de equipamentos")
abline(lm.n_equip, lwd = 2, col = "blue")

# Correlação linear de Pearson
cor(BD$n_equip, BD$price)

###### Analise Bivariada - variavel ordinal (nr_prev_owners) e quantitativa (price) ###########
# O n.º de donos é uma contagem com poucos valores (0 a 9), por isso usa-se Spearman
(rho_donos <- cor.test(x = BD$nr_prev_owners, y = BD$price, method = "spearman", exact = FALSE))

############ Matriz de correlação entre as variáveis quantitativas (Exercício 7) ##############
# Serve para ver a relação com o preço e possíveis problemas de colinearidade entre preditoras
(matriz_correlacao <- round(cor(BD[, c("price", "age", "km", "power_hp",
                                       "nr_prev_owners", "n_equip")]), 3))

# Mapa de calor de correlação
melted_matriz_corr <- melt(matriz_correlacao)

ggplot(data = melted_matriz_corr, aes(x = Var1, y = Var2, fill = value)) +
  geom_tile(color = "white") +
  scale_fill_gradient2(low = "blue", high = "red", mid = "white",
                       midpoint = 0, limit = c(-1, 1), space = "Lab",
                       name = "Correlation") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, vjust = 1, hjust = 1)) +
  labs(x = "", y = "") +
  geom_text(aes(Var1, Var2, label = round(value, 2)), color = "black", size = 3) +
  theme(axis.text = element_text(size = 8))

######## Analise Bivariada - variavel qualitativa (is_used) e quantitativa (price): Eta ########
anova_ <- aov(price ~ is_used, BD)
(Eta_ <- sqrt(etaSquared(anova_)[, 1]))

######## Analise Bivariada - variavel qualitativa (service_history) e quantitativa (price): Eta ########
anova_ <- aov(price ~ service_history, BD)
(Eta_ <- sqrt(etaSquared(anova_)[, 1]))

######## Analise Bivariada - variavel qualitativa (seller_type) e quantitativa (price): Eta ########
anova_ <- aov(price ~ seller_type, BD)
(Eta_ <- sqrt(etaSquared(anova_)[, 1]))

######## Analise Bivariada - variavel qualitativa (brand) e quantitativa (price): Eta ########
anova_ <- aov(price ~ brand, BD)
(Eta_ <- sqrt(etaSquared(anova_)[, 1]))

######## Analise Bivariada - variavel qualitativa (model) e quantitativa (price): Eta ########
anova_ <- aov(price ~ model, BD)
(Eta_ <- sqrt(etaSquared(anova_)[, 1]))

######## Analise Bivariada - variavel qualitativa (fuel) e quantitativa (price): Eta ########
anova_ <- aov(price ~ fuel, BD)
(Eta_ <- sqrt(etaSquared(anova_)[, 1]))

######## Analise Bivariada - variavel qualitativa (body_type) e quantitativa (price): Eta ########
anova_ <- aov(price ~ body_type, BD)
(Eta_ <- sqrt(etaSquared(anova_)[, 1]))

######## Analise Bivariada - variavel qualitativa (gearbox) e quantitativa (price): Eta ########
anova_ <- aov(price ~ gearbox, BD)
(Eta_ <- sqrt(etaSquared(anova_)[, 1]))

######## Analise Bivariada - variavel qualitativa (drive_train) e quantitativa (price): Eta ########
anova_ <- aov(price ~ drive_train, BD)
(Eta_ <- sqrt(etaSquared(anova_)[, 1]))

######### Analise Bivariada - 2 variaveis qualitativas: V de Cramér #############
# Pares de preditoras qualitativas que podem estar relacionadas entre si (colinearidade)

# brand e model: cada modelo pertence a uma só marca
cramersV(BD$brand, BD$model)

# brand e body_type: certas marcas vendem sobretudo certos tipos de carroçaria
cramersV(BD$brand, BD$body_type)

# brand e drive_train: a tração integral é típica de algumas marcas
cramersV(BD$brand, BD$drive_train)

# body_type e drive_train: os SUV costumam ter tração integral
cramersV(BD$body_type, BD$drive_train)

# fuel e gearbox: os elétricos e híbridos são automáticos
cramersV(BD$fuel, BD$gearbox)

# is_used e seller_type: os carros não usados são vendidos por stands
cramersV(BD$is_used, BD$seller_type)

# is_used e service_history: os carros usados têm (ou não) histórico de revisões
cramersV(BD$is_used, BD$service_history)

##########################################################################################
# Etapa 5 - Pré-processamento dos dados e manipulação das variáveis
# (agrupar, juntar, eliminar, transformar e codificar as variáveis)
##########################################################################################

#----- 1. Agrupar: modelos que ficaram com poucos carros depois da limpeza ----------------#
# Na Etapa 1 só ficaram os modelos com >= 25 anúncios, mas depois da limpeza alguns ficaram
# com menos. Aplica-se a mesma regra: os modelos com < 25 carros passam a "Marca - outro".
# (categorias com muito poucos carros podem não aparecer nos dados de treino na Etapa 6)
t_model <- table(BD$model)
(modelos_raros <- names(t_model[t_model < 25]))

BD$model <- as.character(BD$model)
BD$model[BD$model %in% modelos_raros] <- paste(BD$brand[BD$model %in% modelos_raros], "- outro")
BD$model <- as.factor(BD$model)

nlevels(BD$model)
sort(table(BD$model))[1:5]   # as categorias mais pequenas que ficaram
# "Porsche - outro" (11) e "Outras (luxo) - outro" (12) ficam pequenas, mas juntá-las a
# outros grupos misturaria carros com preços muito diferentes, por isso mantêm-se.

#----- 2. Eliminar: brand ------------------------------------------------------------------#
# Na Etapa 4 o V de Cramér entre brand e model deu 1: cada modelo pertence a uma só marca,
# por isso a marca não acrescenta informação ao modelo. Mantém-se o model, que tem mais
# informação (Eta com o preço 0,77 contra 0,61 da marca), e elimina-se a brand.
BD$brand <- NULL

#----- 3. Variáveis correlacionadas: age e km ---------------------------------------------#
# A correlação entre idade e km é 0,75 (Etapa 4). Mantêm-se as duas, porque medem coisas
# diferentes (tempo e uso). A colinearidade será verificada na Etapa 7.

#----- 4. Transformar: preço ---------------------------------------------------------------#
# Compara-se a assimetria (skew) do preço e do log(preço):
describe(BD$price)$skew
describe(log(BD$price))$skew
hist(log(BD$price), main = "log(Preço) - distribuição", col = "lightgrey")
# Depois da limpeza o preço já só é moderadamente assimétrico, e o log(preço) fica mais
# assimétrico (para a esquerda). Por isso o preço não é transformado.

#----- 5. Codificar as variáveis qualitativas ---------------------------------------------#
# Todas as qualitativas estão como fator.
# o R cria automaticamente as variáveis dummy (0/1) dentro do lm() e das árvores,
# por isso não é preciso codificá-las à mão.
str(BD)

#----- 6. Juntar ---------------------------------------------------------------------------#
# Não é necessário juntar variáveis: os agrupamentos de categorias já foram feitos na Etapa 1

################################ Base de dados final #####################################
dim(BD)        # 7404 carros: preço + 13 preditoras
summary(BD)

# Guardar a base de dados final
write.csv(BD, "BD_Carros_Final.csv", row.names = FALSE)

##########################################################################################
# Etapa 6 - Dividir o dataset em conjuntos de treino e de teste
##########################################################################################

BD <- read.csv("BD_Carros_Final.csv", header = TRUE, sep = ",", dec = ".",
               encoding = "UTF-8", stringsAsFactors = TRUE)

BD$is_used         <- as.factor(BD$is_used)
BD$service_history <- as.factor(BD$service_history)
BD$seller_type     <- as.factor(BD$seller_type)

# Divisão 70% treino/30% teste
# Usa-se o createDataPartition (caret) porque, com uma variável alvo numérica, divide
# o preço por quantis e escolhe 70% de cada grupo: assim o treino e o teste ficam com
# distribuições de preço parecidas. O set.seed garante que a divisão é sempre a mesma.

set.seed(123)
index_1 <- createDataPartition(BD$price, p = 0.7, list = FALSE)
train_1 <- BD[index_1, ]
teste_1 <- BD[-index_1, ]

dim(train_1)    # n.º de carros no treino
dim(teste_1)    # n.º de carros no teste

# Confirmar que o preço tem uma distribuição parecida nos dois conjuntos
summary(BD$price)
summary(train_1$price)
summary(teste_1$price)

boxplot(train_1$price, teste_1$price, names = c("Treino", "Teste"),
        main = "Distribuição do preço - Treino vs Teste", col = c("blue", "red"))

# Confirmar que todas as categorias do modelo aparecem no treino
# (se um modelo só existisse no teste, o lm() não conseguiria prever esses carros)
sum(table(train_1$model) == 0)    # deve dar 0

##########################################################################################
# Etapa 7 - Aplicação dos algoritmos de aprendizagem supervisionada:
# Regressão Linear, Árvore de Regressão, Bagging, Florestas Aleatórias e GBM
##########################################################################################
# Todos os modelos são criados só com o conjunto de treino (train_1) e comparados pela
# Validação Cruzada com k=10. O conjunto de teste (teste_1) fica guardado para as
# Etapas 8 e 9 (previsão e avaliação do modelo escolhido).
# A regressão logística não se aplica, porque a variável alvo (price) não é binária.

# Método de reamostragem: Validação Cruzada (com k=10), igual para todos os modelos
cv.control <- trainControl(method = "cv", number = 10, savePredictions = "final")

############################ 1. Regressão Linear Múltipla ################################

# 1: Validação Cruzada (k=10) com todas as preditoras
set.seed(123)
model_lm <- train(price ~ ., data = train_1, method = "lm", trControl = cv.control)

# Sumário do modelo (coeficientes, p-valores e R^2)
summary(model_lm)

# Métricas da Validação Cruzada (RMSE, R^2 e MAE)
model_lm

# 2: Estudo da Colinearidade: VIF
lm_vif <- lm(price ~ ., data = train_1)
vif(lm_vif)

############################ 2. Árvore de Regressão (CART) ###############################

# 1: Árvore criada com o algoritmo CART e validação cruzada interna (xval=10)
# Com o cp padrão (0.01) o xerror ainda estava a descer na última linha da tabela cp,
# ou seja, a árvore parava de crescer antes de se poder podar. Por isso deixa-se a árvore
# crescer mais e depois poda-se.
set.seed(123)
model_tree <- rpart(formula = price ~ ., data = train_1, method = "anova",
                    control = rpart.control(xval = 10, cp = 0.001))

# Tabela do parâmetro de complexidade cp (para a poda)
printcp(model_tree)

# 2: Poda - escolhe-se o cp com menor erro de validação cruzada (xerror)
model_tree$cptable
plotcp(model_tree)
(cp_min <- model_tree$cptable[which.min(model_tree$cptable[, "xerror"]), "CP"])

model_tree_prune <- prune(model_tree, cp = cp_min)
model_tree_party <- as.party(model_tree_prune)
model_tree_party     # n.º de nós da árvore podada
rpart.plot(model_tree_prune, yesno = TRUE)

# RMSE de validação cruzada da árvore podada (para comparar com os outros modelos):
# xerror é o erro relativo ao nó raiz, por isso MSE_cv = xerror * erro do nó raiz
root_error <- model_tree$frame$dev[1] / nrow(train_1)
(model_tree_cv_rmse <- sqrt(min(model_tree$cptable[, "xerror"]) * root_error))

# Importância das variáveis na árvore (soma da redução do SSE em cada divisão)
round(model_tree_prune$variable.importance / sum(model_tree_prune$variable.importance) * 100, 1)


#################################### 3. Bagging ##########################################
set.seed(123)
model_bag <- train(price ~ ., data = train_1, method = "treebag", nbagg = 50,
                   metric = "RMSE", trControl = cv.control)
model_bag

plot(varImp(model_bag), top = 15,
     main = "Importância das Variáveis para o modelo obtido com o método Bagging")

############################## 4. Florestas Aleatórias ###################################

# Em ambas as florestas usam-se 100 árvores (num.trees = 100)
# em vez das 500 por defeito, para reduzir o tempo de execução.

# 1: Florestas Aleatórias com as especificações básicas
set.seed(123)
model_forest <- train(price ~ ., data = train_1, method = "ranger", metric = "RMSE",
                      num.trees = 100, importance = "impurity", tuneLength = 5,
                      trControl = cv.control)
model_forest

# 2: Florestas Aleatórias com Ajustamento dos Hiperparâmetros
# Regras práticas (Complementos sobre Random Forest): mtry = p/3 em regressão e
# min.node.size = 5. Com as dummies criadas a partir dos fatores, o n.º de atributos é:
(p <- ncol(model.matrix(price ~ ., data = train_1)) - 1)
round(p / 3)

# No modelo básico (4.1) o erro desceu sempre com o mtry: o melhor foi o maior (mtry = p).
# Segundo os Complementos, isto acontece quando há poucos preditores relevantes (aqui,
# muitas das dummies do model têm pouca informação). Por isso testam-se valores de mtry
# entre p/3 e p, as duas regras de divisão e tamanhos de nó à volta de 5.
tune_forest <- expand.grid(mtry = c(38, 76, 114), splitrule = c("variance", "extratrees"),
                           min.node.size = c(3, 5))
set.seed(123)
model_forest_tune <- train(price ~ ., data = train_1, method = "ranger", metric = "RMSE",
                           num.trees = 100, tuneGrid = tune_forest,
                           importance = "impurity", trControl = cv.control)
model_forest_tune
model_forest_tune$bestTune

plot(varImp(model_forest_tune), top = 15,
     main = "Importância das Variáveis para o modelo obtido com FA considerando Ajustamento")

######################## 5. Gradient Boosting Machine (GBM) ##############################

# 1: GBM com as especificações básicas
set.seed(123)
model_boosting <- train(price ~ ., data = train_1, method = "gbm",
                        trControl = cv.control, verbose = FALSE)
model_boosting

# 5.2: GBM com Ajustamento dos Hiperparâmetros
# No GBM básico (5.1) o melhor modelo foi o da última linha da grelha (mais árvores e
# árvores mais profundas), sinal de que o modelo ainda podia melhorar nessa direção.
tune_gbm <- expand.grid(interaction.depth = c(5, 7), n.trees = c(500, 1000),
                        shrinkage = 0.1, n.minobsinnode = 10)
set.seed(123)
model_boosting_tune <- train(price ~ ., data = train_1, method = "gbm",
                             tuneGrid = tune_gbm, trControl = cv.control, verbose = FALSE)
model_boosting_tune
model_boosting_tune$bestTune

varImp(model_boosting_tune)
plot(varImp(model_boosting_tune), top = 15,
     main = "Importância das Variáveis para o modelo GBM com Ajustamento")

############ Comparação dos modelos (Validação Cruzada nos dados de treino) ##############
# Para cada modelo do caret, guarda-se o resultado da melhor combinação de hiperparâmetros
melhor <- function(m) m$results[which.min(m$results$RMSE), c("RMSE", "Rsquared", "MAE")]

comparacao <- rbind(
  "Regressão Linear"           = melhor(model_lm),
  "Bagging"                    = melhor(model_bag),
  "Florestas Aleatórias"       = melhor(model_forest),
  "Florestas Aleatórias (aj.)" = melhor(model_forest_tune),
  "GBM"                        = melhor(model_boosting),
  "GBM (aj.)"                  = melhor(model_boosting_tune))
comparacao$Rsquared <- round(comparacao$Rsquared, 3)
comparacao$RMSE     <- round(comparacao$RMSE)
comparacao$MAE      <- round(comparacao$MAE)
comparacao[order(comparacao$RMSE), ]

# A árvore podada (rpart) não é criada com o caret: o seu RMSE de validação cruzada é
model_tree_cv_rmse

##########################################################################################
# Etapa 8 - Validar o modelo escolhido e prever o preço no conjunto de teste
##########################################################################################
# Usa os objetos já criados nas Etapas 6 e 7 (train_1, teste_1, model_boosting_tune):
# não se volta a treinar nada.

# 1: Validação do modelo escolhido: GBM com Ajustamento (model_boosting_tune)
# Foi o modelo com menor RMSE e MAE na validação cruzada (10 folds) da Etapa 7.
model_boosting_tune$bestTune     # hiperparâmetros escolhidos

# Erro em cada uma das 10 partes da validação cruzada: se os valores forem parecidos,
# o modelo é estável (não depende da parte dos dados usada para o testar)
model_boosting_tune$resample
summary(model_boosting_tune$resample$RMSE)

# 2: Previsão do preço para os dados não vistos do conjunto de teste (teste_1)
model_boosting_tune_previsao <- predict(model_boosting_tune, teste_1)

# Tabela com os valores reais, os previstos e o erro de cada carro (Ex8)
tabela <- data.frame(VReais = teste_1$price, VPrevistos = model_boosting_tune_previsao)
tabela$error <- with(tabela, VReais - VPrevistos)
head(tabela)


# Gráfico Previstos vs Reais: quanto mais perto da reta y = x, melhor a previsão
plot(teste_1$price, model_boosting_tune_previsao,
     main = "GBM com Ajustamento: Previstos vs Reais", xlab = "Reais", ylab = "Previstos",
     col = rgb(0, 0, 1, 0.4), pch = 19)
abline(0, 1, col = "red", lwd = 2)

##########################################################################################
# Etapa 9 - Avaliar a performance da previsão feita (sobre o conjunto de teste)
##########################################################################################
# Usa a previsão da Etapa 8 (model_boosting_tune_previsao) e a tabela com o erro de
# cada carro (tabela$error = Reais - Previstos).

# 1: Medidas de erro no conjunto de teste
# RMSE: erro médio em euros, penaliza mais os erros grandes
(model_boosting_tune_rmse <- RMSE(pred = model_boosting_tune_previsao, obs = teste_1$price))

# MAE: erro absoluto médio em euros (quanto, em média, a previsão falha o preço real)
(model_boosting_tune_mae <- MAE(pred = model_boosting_tune_previsao, obs = teste_1$price))

# R^2 no teste: proporção da variação do preço explicada pelo modelo
MSE_teste <- mean(tabela$error^2)
(R_Square_teste <- 1 - (nrow(teste_1) * MSE_teste /
                          sum((teste_1$price - mean(teste_1$price))^2)))

# 2: Comparação treino (validação cruzada da Etapa 7) vs teste
# Se os erros no teste forem parecidos com os da validação cruzada, o modelo não está
# sobreajustado (overfitting) e generaliza bem para carros que nunca viu.
avaliacao <- rbind(
  "Validação cruzada (treino)" = model_boosting_tune$results[
    which.min(model_boosting_tune$results$RMSE), c("RMSE", "Rsquared", "MAE")],
  "Conjunto de teste" = c(model_boosting_tune_rmse, R_Square_teste, model_boosting_tune_mae))
round(avaliacao, 3)

# Erro relativo: MAE em percentagem do preço médio dos carros do teste
round(model_boosting_tune_mae / mean(teste_1$price) * 100, 1)

# 3: Análise dos resíduos
# Resíduos vs valores previstos: devem estar espalhados à volta de 0, sem padrão
plot(tabela$VPrevistos, tabela$error, xlab = "Previstos", ylab = "Resíduos",
     main = "GBM com Ajustamento: Resíduos vs Previstos")
abline(h = 0)

# Histograma dos resíduos: deve estar centrado em 0 (linha vermelha = média)
hist(tabela$error, main = "Distribuição dos Resíduos", col = "lightgrey",
     probability = TRUE, breaks = 50, xlab = "Resíduos")
abline(v = mean(tabela$error), col = "red", lwd = 3)
lines(density(tabela$error), col = "green", lwd = 3)
summary(tabela$error)

# 4: Erro absoluto médio por escalão de preço real (para ver em que carros o modelo
# erra mais - questão Q3 do relatório)
tabela$escalao <- cut(tabela$VReais, breaks = c(0, 20000, 40000, 60000, 100000, 132000),
                      dig.lab = 6)
table(tabela$escalao)                                        # n.º de carros por escalão
aggregate(abs(error) ~ escalao, data = tabela, FUN = mean)   # MAE por escalão


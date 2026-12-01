library(ribd)

pedigrees <- list(
  ifs = list(
    ped = ped(
      id  = c("gf", "gm", "dad", "mom", "child1", "child2"),
      fid = c(0,    0,    "gf",  "gf",  "dad",    "dad"),
      mid = c(0,    0,    "gm",  "gm",  "mom",    "mom"),
      sex = c(1,    2,    1,     2,     1,        1)
    ),
    pair = c("child1", "child2")
  ),

  ihs = list(
    ped = ped(
      id  = c("gf", "gm", "siba", "sibb", "sibc", "childa", "childb"),
      fid = c(0,    0,    "gf",   "gf",   "gf",   "siba",   "sibb"),
      mid = c(0,    0,    "gm",   "gm",   "gm",   "sibc",   "sibc"),
      sex = c(1,    2,    1,      1,      2,      1,        1)
    ),
    pair = c("childa", "childb")
  ),

  ifc = list(
    ped = ped(
      id  = c("gf", "gm", "siba", "sibb", "sibc", "sibd", "childa", "childb"),
      fid = c(0,    0,    "gf",   "gf",   "gf",   "gf",   "siba",   "sibb"),
      mid = c(0,    0,    "gm",   "gm",   "gm",   "gm",   "sibc",   "sibd"),
      sex = c(1,    2,    1,      1,      2,      2,      1,        1)
    ),
    pair = c("childa", "childb")
  )
)

results <- do.call(rbind, lapply(names(pedigrees), function(rel_name) {
  entry <- pedigrees[[rel_name]]
  j <- condensedIdentity(entry$ped, ids = entry$pair)
  phi <- kinship(entry$ped, ids = entry$pair)

  data.frame(
    rel         = rel_name,
    D1          = j[1],
    D2          = j[2],
    D3          = j[3],
    D4          = j[4],
    D5          = j[5],
    D6          = j[6],
    D7          = j[7],
    D8          = j[8],
    D9          = j[9],
    kinship     = phi,
    row.names   = NULL
  )
}))

# outbred values are here
print(basicRelationships)
# inbred we calculate ourselves
print(results)
# for inbred and unrelated:
# Inbreeding of each individual = kinship of parents = 1/4
# So odds of each state are (1/4 + 3/4)*(1/4 + 3/4)
